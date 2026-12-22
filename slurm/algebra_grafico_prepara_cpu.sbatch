#!/usr/bin/env bash
# Uso: sbatch slurm/algebra_grafico_prepara_cpu.sbatch prepara | verifica | nt-ingressi CONFIG
# CONFIG è uno dei JSON in config/algebra_grafico/.
#SBATCH --job-name=lvl-algebra-prepara
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
op=${1:?prepara, verifica o nt-ingressi}
cfg=-
case "$op" in
  prepara|verifica) [[ $# == 1 ]] || exit 2 ;;
  nt-ingressi) [[ $# == 2 ]] || exit 2; cfg=$2 ;;
  *) echo "Operazione sconosciuta: $op" >&2; exit 2 ;;
esac
if [[ $cfg != - ]]; then
case "$cfg" in
  config/algebra_grafico/sviluppo-1-neutra-trascritta.json|\
  config/algebra_grafico/sviluppo-1-neutra-trascritta-think.json|\
  config/algebra_grafico/sviluppo-1-trascritta-think.json)
    nome=${cfg#config/algebra_grafico/sviluppo-1-}
    nome=${nome%.json}
    prefisso=nt- ;;
  *) echo "Configurazione sconosciuta: $cfg" >&2; exit 2 ;;
esac
fi
export SEED=0 CONFIG_PATH="$cfg"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
base="$OUTPUT_ROOT/algebra-grafico"
mkdir -p "$MPLCONFIGDIR" "$base"
pac="$DATA_ROOT/algebra-grafico/sviluppo-1"
out="$base/verifica-$SLURM_JOB_ID.json"
if [[ $op == nt-ingressi ]]; then
  out="$base/$nome-ingressi-$SLURM_JOB_ID.json"
  args=(--config "$cfg")
else
  if [[ $op == prepara ]]; then
    if ! srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py prepara --out "$pac"; then
      ledger_note failed "algebra dal grafico: preparazione -> $pac"
      exit 1
    fi
    op=verifica
  fi
  args=(--pacchetto "$pac")
fi
if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py "$op" "${args[@]}" --out "$out"; then
  ledger_note ok "algebra dal grafico: $op ${args[*]} -> $out"
else
  ledger_note failed "algebra dal grafico: $op ${args[*]} -> $out"
  exit 1
fi
