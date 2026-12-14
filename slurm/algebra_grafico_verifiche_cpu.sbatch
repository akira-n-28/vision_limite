#!/usr/bin/env bash
# Pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28.10-28.12), job CPU prima di una misura sulla trascritta:
# - test dall'esito noto (tests/test_algebra_grafico.py) coi dati autentici obbligatori: il punteggio dell'inferenza
#   32730 riproduce i conteggi del 32731, quello dell'inferenza 32771 il punteggio del 32772 e quello dell'inferenza
#   32774 il punteggio del 32775; copie con gli stessi ID ma digest della config incompatibile, budget per riga alterato
#   o prefill diverso dal contratto sono rifiutate; il punteggio col <think> aperto dà gli esiti noti su inferenze finte
#   di C3 e di Violetto;
# - modo nt (§28.10): chiavi effettive delle sei istanze della prova tecnica del pacchetto sviluppo-1
#   (scripts/algebra_grafico.py chiavi), poi ingressi della condizione neutra_trascritta (nt-ingressi): abbinamenti dei
#   32 ID, digest registrato nella config della misura e prompt effettivi col processore di C3;
# - modo think (§28.11): ingressi di neutra_trascritta_think (nt-ingressi con la sua config): gli stessi del job 32771,
#   e prompt uguali a quelli del 32771 con <think> al posto di <think></think>;
# - modo tt (§28.12): ingressi di trascritta_think (nt-ingressi con la sua config): il testo della trascritta senza
#   immagine, uguale a quello del 32771 e del 32774, e prompt di Violetto uguali a quelli della trascritta del 32730
#   con <think> al posto di <think></think>.
# Uso: sbatch slurm/algebra_grafico_verifiche_cpu.sbatch         (modo nt)
#      sbatch slurm/algebra_grafico_verifiche_cpu.sbatch think
#      sbatch slurm/algebra_grafico_verifiche_cpu.sbatch tt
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
mode=${1:-nt}
case $mode in
  nt) cfg=config/algebra_grafico/sviluppo-1-neutra-trascritta.json ;;
  think) cfg=config/algebra_grafico/sviluppo-1-neutra-trascritta-think.json ;;
  tt) cfg=config/algebra_grafico/sviluppo-1-trascritta-think.json ;;
  *) echo "modo sconosciuto: $mode" >&2; exit 2 ;;
esac
source /home/lebone/vision_limite/config/paths.env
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
ingressi="$OUTPUT_ROOT/algebra-grafico/${mode}-ingressi-${SLURM_JOB_ID}.json"
failed=()
echo "=== test"
srun "$RUN_PYTHON" -u -B tests/test_algebra_grafico.py || failed+=(test)
if [[ $mode == nt ]]; then
  echo "=== chiavi della prova"
  srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py chiavi --out "$chiavi" || failed+=(chiavi)
  outs="$chiavi $ingressi"
  ok_msg="test coi dati del 32730, chiavi della prova e ingressi neutra_trascritta conformi"
elif [[ $mode == think ]]; then
  outs="$ingressi"
  ok_msg="test (32772 riprodotto, <think> aperto su dati finti) e ingressi neutra_trascritta_think conformi"
else
  outs="$ingressi"
  ok_msg="test (32772 e 32775 riprodotti, <think> aperto su dati finti) e ingressi trascritta_think di Violetto conformi"
fi
echo "=== ingressi ($mode)"
srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py nt-ingressi --config "$cfg" --out "$ingressi" || failed+=(nt-ingressi)
if (( ${#failed[@]} == 0 )); then
  ledger_note ok "algebra dal grafico: $ok_msg -> $outs"
else
  ledger_note failed "algebra dal grafico: verifiche ($mode) non conformi (${failed[*]}) -> $outs"
  exit 1
fi
