#!/usr/bin/env bash
# Pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28), job CPU: punteggio delle predizioni di un job di
# inferenza col correttore registrato (scripts/algebra_grafico.py punteggio): conteggi per compito e condizione, numero
# principale, coppie controfattuali, costo, tavola degli esempi.
# Prima di scrivere controlla che config, manifest dell'inferenza e predizioni corrispondano (digest della config e del
# lotto, condizioni, ID e budget per riga) e altrimenti rifiuta.
# Uso: sbatch --dependency=afterok:<inferenza> --kill-on-invalid-dep=yes slurm/algebra_grafico_punteggio_cpu.sbatch <job inferenza>
#      ... slurm/algebra_grafico_punteggio_cpu.sbatch <job inferenza> nt   (§28.10: neutra_trascritta contro le tre
#                                                                         condizioni archiviate del job 32730)
#      ... slurm/algebra_grafico_punteggio_cpu.sbatch <job inferenza> think (§28.11: col <think> aperto, contro
#                                                                         neutra_trascritta del 32771 e le tre del 32730)
#      ... slurm/algebra_grafico_punteggio_cpu.sbatch <job inferenza> tt    (§28.12: Violetto col <think> aperto, contro
#                                                                         le misure del 32774, del 32771 e del 32730)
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
job=${1:?job di inferenza}
mode=${2:-tre}
source /home/lebone/vision_limite/config/paths.env
cfg=config/algebra_grafico/sviluppo-1.json
if [[ $mode == nt ]]; then cfg=config/algebra_grafico/sviluppo-1-neutra-trascritta.json; fi
if [[ $mode == think ]]; then cfg=config/algebra_grafico/sviluppo-1-neutra-trascritta-think.json; fi
if [[ $mode == tt ]]; then cfg=config/algebra_grafico/sviluppo-1-trascritta-think.json; fi
export SEED=0 CONFIG_PATH=$cfg
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
case $mode in
  tre) inf="$OUTPUT_ROOT/algebra-grafico/inferenza-${job}"; out="$OUTPUT_ROOT/algebra-grafico/punteggio-${SLURM_JOB_ID}"; cmd=punteggio ;;
  nt) inf="$OUTPUT_ROOT/algebra-grafico/neutra-trascritta-${job}"; out="$OUTPUT_ROOT/algebra-grafico/punteggio-nt-${SLURM_JOB_ID}"; cmd=nt-punteggio ;;
  think) inf="$OUTPUT_ROOT/algebra-grafico/neutra-trascritta-think-${job}"; out="$OUTPUT_ROOT/algebra-grafico/punteggio-think-${SLURM_JOB_ID}"; cmd=nt-punteggio ;;
  tt) inf="$OUTPUT_ROOT/algebra-grafico/trascritta-think-${job}"; out="$OUTPUT_ROOT/algebra-grafico/punteggio-tt-${SLURM_JOB_ID}"; cmd=nt-punteggio ;;
  *) echo "modo sconosciuto: $mode" >&2; exit 2 ;;
esac
if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py "$cmd" --config "$cfg" --inferenza "$inf" --out "$out"; then
  ledger_note ok "algebra dal grafico: punteggio ($mode) dell'inferenza $job -> $out/punteggio.json"
else
  ledger_note failed "algebra dal grafico: punteggio ($mode) dell'inferenza $job non riuscito o rifiutato -> $out"
  exit 1
fi
