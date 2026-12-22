#!/usr/bin/env bash
# Uso: sbatch slurm/algebra_grafico_gpu.sbatch CONFIG
# CONFIG è uno dei JSON in config/algebra_grafico/.
#SBATCH --job-name=lvl-algebra-gpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
[[ $# == 1 ]] || exit 2
cfg=$1
case "$cfg" in
  config/algebra_grafico/sviluppo-1.json) nome=inferenza; prefisso= ;;
  config/algebra_grafico/sviluppo-1-neutra-trascritta.json|\
  config/algebra_grafico/sviluppo-1-neutra-trascritta-think.json|\
  config/algebra_grafico/sviluppo-1-trascritta-think.json)
    nome=${cfg#config/algebra_grafico/sviluppo-1-}
    nome=${nome%.json}
    prefisso=nt- ;;
  *) echo "Configurazione sconosciuta: $cfg" >&2; exit 2 ;;
esac
export SEED=0 CONFIG_PATH="$cfg"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
base="$OUTPUT_ROOT/algebra-grafico"
mkdir -p "$MPLCONFIGDIR" "$base"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
op=${prefisso}inferenza
out="$base/$nome-$SLURM_JOB_ID"
args=(--config "$cfg")
if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py "$op" "${args[@]}" --out "$out"; then
  ledger_note ok "algebra dal grafico: $op ${args[*]} -> $out"
else
  ledger_note failed "algebra dal grafico: $op ${args[*]} -> $out"
  exit 1
fi
