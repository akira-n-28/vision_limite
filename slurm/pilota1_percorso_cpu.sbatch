#!/usr/bin/env bash
# Verifiche CPU del pilota 1 prima dei tre addestramenti comparativi (docs/SCHEDA_PILOTA_1.md §§7.4, 8, 10):
# 1. test CPU: correttore e metrica per coppie, trainer comune con modelli finti, passo del job 31878, ordine delle patch,
#    regola cieca, insiemi e coppie;
# 2. scripts/pilota1_percorso_cpu.py: percorso dei dati del trainer sui dati veri del job 31880 col tokenizer di Violetto
#    (addestramento filtrato, esempi nei due ordini, lotti, training e ripresa con modello finto, valutazione sullo
#    sviluppo con predizioni di prova unite alla chiave dopo l'inferenza). Il riservato non si apre;
# 3. scripts/pilota1_revisione_selezione.py: le 5 coppie di sviluppo con incroci stretti o quasi contatti e 5 coppie di
#    controllo con le stesse transizioni, per la revisione visiva cieca costruita poi sul portatile.
# Solo CPU, nessun peso. Uscite in outputs/pilota1-percorso/cpu-<job> e outputs/pilota1-revisione/intersezioni-<job>.
# Con l'argomento "solo-test" esegue soltanto il punto 1 (regressioni su un commit nuovo, senza nuove uscite).
#SBATCH --job-name=lvl-p1-percorso
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" TMPDIR="$CACHE_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$OUTPUT_ROOT/pilota1-percorso" "$OUTPUT_ROOT/pilota1-revisione"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

sets="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
out="$OUTPUT_ROOT/pilota1-percorso/cpu-${SLURM_JOB_ID}"
sel="$OUTPUT_ROOT/pilota1-revisione/intersezioni-${SLURM_JOB_ID}"
for t in tests/test_pilota1_correttore.py tests/test_pilota1_addestramento.py tests/test_pilota1_minibatch.py \
         tests/test_encoder_order.py tests/test_cieco.py tests/test_pilota1_insiemi.py tests/test_pilota1.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "pilota 1, verifiche CPU prima dei training: $t fallito, percorso e selezione non eseguiti"
    exit 1
  fi
done
if [ "${1:-}" = "solo-test" ]; then
  ledger_note ok "pilota 1, verifiche CPU: solo i test (correttore, trainer, passo, ordine, regola cieca, insiemi, coppie) superati"
  exit 0
fi
if ! srun "$RUN_PYTHON" -u -B scripts/pilota1_percorso_cpu.py --insiemi "$sets" --chiave-sviluppo "$key" --out "$out"; then
  ledger_note failed "pilota 1, percorso dei dati del trainer: controllo fallito -> $out"
  exit 1
fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_revisione_selezione.py --insiemi "$sets" --out "$sel"; then
  ledger_note ok "pilota 1, verifiche CPU prima dei training: test, percorso dei dati -> $out, selezione per la revisione delle intersezioni -> $sel"
else
  ledger_note failed "pilota 1, selezione per la revisione delle intersezioni: controllo fallito -> $sel"
  exit 1
fi
