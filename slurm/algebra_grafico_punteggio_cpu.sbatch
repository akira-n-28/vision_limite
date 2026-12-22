#!/usr/bin/env bash
# Uso: sbatch slurm/algebra_grafico_punteggio_cpu.sbatch CONFIG JOB_INFERENZA
# CONFIG è uno dei JSON in config/algebra_grafico/.
#SBATCH --job-name=lvl-algebra-punteggio
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
[[ $# == 2 && $2 =~ ^[0-9]+$ ]] || exit 2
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
lagrange_prologue cpu
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
base="$OUTPUT_ROOT/algebra-grafico"
mkdir -p "$MPLCONFIGDIR" "$base"
op=${prefisso}punteggio
out="$base/punteggio-$nome-$SLURM_JOB_ID"
args=(--config "$cfg" --inferenza "$base/$nome-$2")
if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py "$op" "${args[@]}" --out "$out"; then
  ledger_note ok "algebra dal grafico: $op ${args[*]} -> $out"
else
  ledger_note failed "algebra dal grafico: $op ${args[*]} -> $out"
  exit 1
fi
