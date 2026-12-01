#!/usr/bin/env bash
# Primo run F1 di Limite-VL (docs/SCHEDA_PILOTA_1.md §11): scripts/pilota1_addestramento.py addestra con
# config/runs/f1-proiettore-1-siglip2.json sulla selezione di data/f1/proiettore-1. Si addestrano il proiettore 2×2 +
# MLP, nuovo, e i due vettori dei delimitatori; SigLIP2 e Violetto restano congelati. Una passata sulle scene della
# selezione, con predizioni greedy a batch 1 ai passi di valutazione e alla fine sui pacchetti della config.
# Se la cartella del run esiste riprende dall'ultimo checkpoint valido (--riprendi) e completa le predizioni mancanti.
# Il riservato non si tocca. Uso: sbatch slurm/f1_run.sbatch. Uscite in outputs/f1-proiettore-1/run.
#SBATCH --job-name=lvl-f1-run
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-proiettore-1-siglip2.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-proiettore-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/f1-proiettore-1/run"
extra=()
if [ -d "$out" ]; then extra=(--riprendi); echo "ripresa di $out"; fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py addestra --config "$CONFIG_PATH" \
     --dati "$DATA_ROOT/f1/proiettore-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out" ${extra[@]+"${extra[@]}"}; then
  ledger_note ok "F1, run del proiettore: una passata e predizioni ai checkpoint di valutazione -> $out"
else
  ledger_note failed "F1, run del proiettore: non conforme o interrotto -> $out (ripartire con lo stesso comando)"
  exit 1
fi
