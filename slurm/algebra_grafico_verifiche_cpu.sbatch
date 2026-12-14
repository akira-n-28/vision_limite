#!/usr/bin/env bash
# Pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28.10), job CPU prima della misura neutra_trascritta:
# - test dall'esito noto (tests/test_algebra_grafico.py) coi dati autentici obbligatori: il punteggio dell'inferenza
#   32730 riproduce i conteggi del 32731; copie con gli stessi ID ma digest della config incompatibile o budget per riga
#   alterato sono rifiutate;
# - chiavi effettive delle sei istanze della prova tecnica del pacchetto sviluppo-1 (scripts/algebra_grafico.py
#   chiavi): ogni chiave rigenera la specifica archiviata; il pacchetto si legge soltanto e i digest restano quelli;
# - ingressi della condizione neutra_trascritta (nt-ingressi): abbinamenti dei 32 ID, digest registrato nella config
#   della misura e prompt effettivi col processore di C3 (token immagine e testo integrale).
# Uso: sbatch slurm/algebra_grafico_verifiche_cpu.sbatch
#SBATCH --job-name=lvl-algebra-verifiche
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
cfg=config/algebra_grafico/sviluppo-1-neutra-trascritta.json
export SEED=0 CONFIG_PATH=$cfg
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export LIMITE_TEST_DIR="${LIMITE_TEST_DIR:-$OUTPUT_ROOT/tmp-test}" LIMITE_ALGEBRA_DATI=1
mkdir -p "$MPLCONFIGDIR" "$LIMITE_TEST_DIR" "$OUTPUT_ROOT/algebra-grafico"
chiavi="$OUTPUT_ROOT/algebra-grafico/chiavi-prova-${SLURM_JOB_ID}.json"
ingressi="$OUTPUT_ROOT/algebra-grafico/nt-ingressi-${SLURM_JOB_ID}.json"
failed=()
echo "=== test"
srun "$RUN_PYTHON" -u -B tests/test_algebra_grafico.py || failed+=(test)
echo "=== chiavi della prova"
srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py chiavi --out "$chiavi" || failed+=(chiavi)
echo "=== ingressi neutra_trascritta"
srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py nt-ingressi --config "$cfg" --out "$ingressi" || failed+=(nt-ingressi)
if (( ${#failed[@]} == 0 )); then
  ledger_note ok "algebra dal grafico: test coi dati del 32730, chiavi della prova e ingressi neutra_trascritta conformi -> $chiavi $ingressi"
else
  ledger_note failed "algebra dal grafico: verifiche non conformi (${failed[*]}) -> $chiavi $ingressi"
  exit 1
fi
