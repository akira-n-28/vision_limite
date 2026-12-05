#!/usr/bin/env bash
# Norm dei rami dopo il 2×2 in C e F (docs/SCHEDA_PILOTA_1.md §23), collaudo GPU: scripts/f1_architetture_3.py collaudo
# sulle config config/runs/f1-architetture-3-{C,F}.json coi pesi iniziali della serie 3 (outputs/f1-architetture-3/iniziale),
# contro le C e F storiche (pesi del 32112, run 32166 e 32169, collaudo 32145): quattro patch distinguibili e percorso
# reale contro il calcolo indipendente, passo zero uguale alle storiche, reiniezione RMS in FP32, perturbazioni, cache,
# 12 passi del trainer (stessi 192 esempi, schedule sui 3.605 passi), γ e β aggiornati, backbone congelati, checkpoint
# nuovi e storici ricaricati e rifiutati incrociati, costo. Nessun training completo. Esce con 1 se un controllo fallisce.
# Il riservato non si tocca.
# Uso: sbatch --dependency=afterok:<verifica> slurm/f1_architetture_3_collaudo.sbatch
#SBATCH --job-name=lvl-f1a3-collaudo
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-3-C.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
storici="$OUTPUT_ROOT/f1-architetture-2/run"
for x in C F; do
  test -f "config/runs/f1-architetture-3-$x.json"
  test -f "$OUTPUT_ROOT/f1-architetture-3/iniziale/$x/vl_adapter.safetensors"
  test -f "$storici/$x/checkpoint/passo-003605/vl_adapter.safetensors"
done
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid --format=csv,noheader || true

out="$OUTPUT_ROOT/f1-architetture-3/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_3.py collaudo --configs config/runs \
     --iniziali "$OUTPUT_ROOT/f1-architetture-3/iniziale" --precedenti "$OUTPUT_ROOT/f1-architetture-2/iniziale" \
     --storici "$storici" --riferimento-rms "$OUTPUT_ROOT/f1-architetture-2-rms/collaudo-32145" \
     --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out"; then
  ledger_note ok "F1 norm dei rami dopo il 2x2, collaudo GPU di C e F conforme -> $out/collaudo.json"
else
  ledger_note failed "F1 norm dei rami dopo il 2x2, collaudo GPU di C e F non conforme -> $out/collaudo.json"
  exit 1
fi
