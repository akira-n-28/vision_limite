#!/usr/bin/env bash
# Latenza fino al primo token di C e F con la norm dei rami dopo il 2×2 (docs/SCHEDA_PILOTA_1.md §23), GPU:
# scripts/f1_architetture_3_latenza.py col metodo del §22.5 sui checkpoint finali nuovi (C3, F3:
# outputs/f1-architetture-3/run/<X>/checkpoint/passo-003605), che decidono, e sui finali storici (C2, F2: run 32166 e
# 32169) come riferimento descrittivo, caricati insieme sulla stessa GPU; 40 ingressi del campione registrato, batch 1,
# 3 riscaldamenti, 5 giri con l'ordine ruotato, 5 ripetizioni; token cronometrato controllato contro generate().
# Uso: sbatch --dependency=afterok:<run C>:<run F> slurm/f1_architetture_3_latenza.sbatch.
# Uscite in outputs/f1-architetture-3/latenza-<job>.
#SBATCH --job-name=lvl-f1a3-latenza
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
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
ck=()
for x in C F; do
  for v in "${x}3=$OUTPUT_ROOT/f1-architetture-3/run/$x" "${x}2=$OUTPUT_ROOT/f1-architetture-2/run/$x"; do
    d="${v#*=}/checkpoint/passo-003605"
    test -f "$d/vl_adapter.safetensors"
    ck+=(--checkpoint "${v%%=*}=$d")
  done
done
out="$OUTPUT_ROOT/f1-architetture-3/latenza-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_3_latenza.py "${ck[@]}" \
     --campione config/diagnosi/f1-architetture-2-rami-campione.json --dati "$DATA_ROOT/f1/mm-1" --out "$out"; then
  ledger_note ok "F1 norm dei rami dopo il 2x2, latenza conforme -> $out/latenza.json"
else
  ledger_note failed "F1 norm dei rami dopo il 2x2, latenza non conforme o interrotta -> $out"
  exit 1
fi
