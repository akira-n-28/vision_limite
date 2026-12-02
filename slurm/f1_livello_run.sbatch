#!/usr/bin/env bash
# Un ramo del confronto F1 fra livelli di SigLIP2 (docs/SCHEDA_PILOTA_1.md §15): scripts/pilota1_addestramento.py addestra
# con config/runs/f1-livello-1-<ramo>.json (limite-vl-f1/3; ultimo = blocco 26, penultimo = 25, terzultimo = 24) sul mix di
# data/f1/zero-1, dalla copia unica dei pesi iniziali (outputs/f1-livello-1/iniziale, sha256 e impronta verificati
# all'avvio), con la ricetta del run 31992: 3.605 passi a batch 16, NorMuon lr 0,012 sulle matrici, predizioni ai passi
# 500 e 2.000 e alla fine. SigLIP2 e Violetto congelati. Se la cartella del run esiste riprende dall'ultimo checkpoint
# (--riprendi) e completa le predizioni mancanti. Il riservato non si tocca.
# Uso: sbatch slurm/f1_livello_run.sbatch ultimo|penultimo|terzultimo. Uscite in outputs/f1-livello-1/<ramo>.
#SBATCH --job-name=lvl-f1l-run
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
ramo="${1:?uso: sbatch slurm/f1_livello_run.sbatch ultimo|penultimo|terzultimo}"
case "$ramo" in ultimo|penultimo|terzultimo) ;; *) echo "ramo non valido: $ramo" >&2; exit 2 ;; esac
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH="config/runs/f1-livello-1-${ramo}.json"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-livello-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader || true

out="$OUTPUT_ROOT/f1-livello-1/$ramo"
extra=()
if [ -d "$out" ]; then extra=(--riprendi); echo "ripresa di $out"; fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py addestra --config "$CONFIG_PATH" \
     --dati "$DATA_ROOT/f1/zero-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --parti-da "$OUTPUT_ROOT/f1-livello-1/iniziale" --out "$out" ${extra[@]+"${extra[@]}"}; then
  ledger_note ok "F1 fra livelli, ramo $ramo: 3.605 passi e predizioni ai passi 500, 2.000 e alla fine -> $out"
else
  ledger_note failed "F1 fra livelli, ramo $ramo: non conforme o interrotto -> $out (ripartire con lo stesso comando)"
  exit 1
fi
