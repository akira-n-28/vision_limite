#!/usr/bin/env bash
# Verifica CPU di una ricetta prima del training: scripts/pilota1_addestramento.py ricetta <run>.json --verifica.
# Stessi caricamento della ricetta, controlli (corpus col manifest della ricetta, file, selezione e PNG col manifest
# originale, insiemi, adapter iniziale, pesi di Violetto e dell'encoder, destinazione nuova o ripresa compatibile) e
# costruttore del piano dell'avvio ordinario di slurm/train.sbatch; si ferma prima di CUDA: nessun dispositivo, nessun
# modello, nessuna scrittura nella destinazione. Con un consumati.tsv di riferimento confronta il piano coppia
# (passo, ID) per coppia. Uscite in $OUTPUT_ROOT/ricette-verifica/<job>: verifica-<job>.json e piano.tsv.
# Uso: sbatch slurm/train_verifica_cpu.sbatch config/runs/<run>.json [consumati.tsv di riferimento]
#SBATCH --job-name=lvl-train-verifica
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
ricetta="${1:?uso: sbatch slurm/train_verifica_cpu.sbatch config/runs/<run>.json [consumati.tsv]}"
riferimento="${2:-}"
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$ricetta"
if [[ -n $riferimento ]]; then test -f "$riferimento"; fi
export SEED=- CONFIG_PATH="$ricetta"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/ricette-verifica"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/ricette-verifica/$SLURM_JOB_ID"
extra=()
if [[ -n $riferimento ]]; then extra=(--riferimento-consumati "$riferimento"); fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py ricetta "$ricetta" --verifica --out "$out" \
     ${extra[@]+"${extra[@]}"}; then
  ledger_note ok "verifica CPU della ricetta $ricetta${riferimento:+ contro $riferimento}: conforme -> $out"
else
  ledger_note failed "verifica CPU della ricetta $ricetta: non conforme -> $out"
  exit 1
fi
