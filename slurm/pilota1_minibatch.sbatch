#!/usr/bin/env bash
# Primo passo di addestramento del pilota 1 con i tre encoder (scripts/pilota1_minibatch.py; docs/SCHEDA_PILOTA_1.md §10).
# Prima tests/test_pilota1_minibatch.py su CPU. Poi, per SigLIP2 so400m, Kanana-2 medium e Kanana-2 tiny, con i pesi
# reali: un passo con Violetto e l'encoder congelati e un proiettore nuovo sui due PNG nativi di sviluppo
# (coords-01-b entro 1024 patch, intersections-03-b oltre), confronto delle feature da sola e nel minibatch, scala delle
# feature, memoria e tempi. Una GPU, nessun checkpoint: il job finisce dopo il collaudo. Rapporto in
# outputs/pilota1-encoder/minibatch-<job>.json.
#SBATCH --job-name=lvl-p1-minibatch
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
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
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/pilota1-encoder"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/pilota1-encoder/minibatch-${SLURM_JOB_ID}.json"
if ! srun "$RUN_PYTHON" -B tests/test_pilota1_minibatch.py; then
  ledger_note failed "pilota 1, primo passo con i tre encoder: tests/test_pilota1_minibatch.py fallito, nessun passo"
  exit 1
fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_minibatch.py --scene "$DATA_ROOT/pilota-1/sviluppo-1" \
     --ingressi "$OUTPUT_ROOT/pilota1-encoder/cpu-31876/ingressi.tsv" --out "$out"; then
  ledger_note ok "pilota 1, primo passo con i tre encoder (SigLIP2, Kanana-2 medium e tiny): esiti conformi -> $out"
else
  ledger_note failed "pilota 1, primo passo con i tre encoder: almeno un esito non conforme o errore -> $out"
  exit 1
fi
