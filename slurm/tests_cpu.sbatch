#!/usr/bin/env bash
# Uso: tests_cpu.sbatch [--asset] [--estesi] [tests/test_X.py ...]
# Di base prove locali ridotte. --asset richiede gli originali, --estesi aggiunge
# riprese, censimenti e matrici grandi. Insieme includono la riproduzione integrale v3.
#SBATCH --job-name=lvl-tests
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
export LIMITE_TEST_ASSET=0 LIMITE_TEST_ESTESI=0
while (( $# )); do
  case "$1" in
    --asset) export LIMITE_TEST_ASSET=1 ;;
    --estesi) export LIMITE_TEST_ESTESI=1 ;;
    --*) echo "Opzione non valida: $1" >&2; exit 2 ;;
    *) break ;;
  esac
  shift
done
tests=("$@")
(( ${#tests[@]} )) || tests=(tests/test_*.py)
for t in "${tests[@]}"; do
  [[ $t =~ ^tests/test_[a-zA-Z0-9_]+\.py$ && -f $t ]] || { echo "test non valido: $t" >&2; exit 2; }
done
label=" asset=$LIMITE_TEST_ASSET estesi=$LIMITE_TEST_ESTESI"
if (( $# )); then label+=" (${tests[*]})"; fi
echo "tests_cpu$label"
source slurm/prologue.sh
lagrange_prologue cpu
echo "=== file modificati o nuovi rispetto a HEAD: id git del contenuto provato"
git ls-files -m -o --exclude-standard | while IFS= read -r f; do
  if [[ -f $f ]]; then printf '%s  %s\n' "$(git hash-object -- "$f")" "$f"; fi
done
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# test_synth.py e test_latex_render.py disegnano con matplotlib: configurazione e cache dentro il progetto
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
# File temporanei dei test che lo leggono (test_ricetta: esclusiva e registrazione) sul filesystem condiviso del progetto
# invece che nel /tmp del nodo: il lock della destinazione passa da quel filesystem.
export LIMITE_TEST_DIR="${LIMITE_TEST_DIR:-$OUTPUT_ROOT/tmp-test}"
mkdir -p "$LIMITE_TEST_DIR"
echo "LIMITE_TEST_DIR=$LIMITE_TEST_DIR"
failed=()
for t in "${tests[@]}"; do
  echo "=== $t"
  srun "$RUN_PYTHON" -B "$t" || failed+=("$t")
done
if (( ${#failed[@]} == 0 )); then
  ledger_note ok "tests_cpu$label"
else
  ledger_note failed "tests_cpu$label: ${failed[*]}"
  exit 1
fi
