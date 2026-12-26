#!/usr/bin/env bash
# Verifica CPU di una ricetta prima del training: scripts/pilota1_addestramento.py ricetta <run>.json --verifica.
# Stessi caricamento della ricetta, controlli (corpus col manifest della ricetta, file, selezione e PNG col manifest
# originale, insiemi, adapter iniziale, pesi di Violetto e dell'encoder, destinazione nuova o ripresa compatibile) e
# costruttore del piano dell'avvio ordinario di slurm/train.sbatch; si ferma prima di CUDA: nessun dispositivo, nessun
# modello, nessuna scrittura nella destinazione. Con un consumati.tsv di riferimento confronta il piano col criterio
# richiesto: `coppie` (ogni coppia passo-ID uguale: riprodurre un run) o `sequenza` (stessi ID nello stesso ordine con
# confini dei lotti diversi: un piano con un altro batch). Rapporto, output e ledger distinguono la preparazione (valida
# o no) dal criterio (rispettato o no); uscita 0 conforme, 1 preparazione non valida, 3 criterio non rispettato.
# Uscite in $OUTPUT_ROOT/ricette-verifica/<job>: verifica-<job>.json e piano.tsv.
# Uso, due forme distinte dal numero di argomenti:
#   sbatch slurm/train_verifica_cpu.sbatch config/runs/<run>.json                        (solo la preparazione)
#   sbatch slurm/train_verifica_cpu.sbatch config/runs/<run>.json <consumati.tsv> coppie|sequenza
# Argomenti incompleti (un altro numero, una ricetta o un riferimento vuoti, un criterio vuoto o diverso) o file
# assenti: uscita 2 prima di srun e del ledger.
#SBATCH --job-name=lvl-train-verifica
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
uso="uso: sbatch slurm/train_verifica_cpu.sbatch config/runs/<run>.json [<consumati.tsv> coppie|sequenza]"
rifiuta() { printf 'argomenti non validi: %s\n%s\n' "$1" "$uso" >&2; exit 2; }
case $# in
  1) ricetta=$1 riferimento="" criterio="" confronta=0 ;;
  3) ricetta=$1 riferimento=$2 criterio=$3 confronta=1
     [[ -n $riferimento ]] || rifiuta "consumati.tsv di riferimento vuoto"
     [[ $criterio == coppie || $criterio == sequenza ]] || rifiuta "criterio '$criterio', ammessi coppie e sequenza" ;;
  *) rifiuta "$# argomenti: uno (la ricetta) o tre (ricetta, consumati.tsv, criterio)" ;;
esac
[[ -n $ricetta ]] || rifiuta "ricetta vuota"
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
[[ -f $ricetta ]] || { echo "file non trovato: ricetta $ricetta" >&2; exit 2; }
if (( confronta )) && [[ ! -f $riferimento ]]; then echo "file non trovato: consumati.tsv $riferimento" >&2; exit 2; fi
export SEED=- CONFIG_PATH="$ricetta"
source slurm/prologue.sh
if [[ $ricetta =~ ^config/runs/prevenzione-c3-(s|v|t|vt)\.json$ ]]; then
  export SEED=20261225 TOKENIZERS_PARALLELISM=false
  trap 'ledger_note failed "controlli iniziali CPU $ricetta"' ERR
  [[ $criterio == coppie ]]
  "$RUN_PYTHON" -B scripts/prevenzione_guardia.py verifica
  trap - ERR
fi
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/ricette-verifica"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/ricette-verifica/$SLURM_JOB_ID"
extra=()
confronto="nessun confronto richiesto"
esito_confronto=""
if (( confronta )); then
  extra=(--riferimento-consumati "$riferimento" --criterio "$criterio")
  confronto="confronto con $riferimento, criterio $criterio"
  esito_confronto=": rispettato"
fi
set +e
srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py ricetta "$ricetta" --verifica --out "$out" \
  ${extra[@]+"${extra[@]}"}
code=$?
set -e
case $code in
  0) ledger_note ok "verifica CPU della ricetta $ricetta: preparazione valida; $confronto$esito_confronto; conforme -> $out" ;;
  3) ledger_note failed "verifica CPU della ricetta $ricetta: preparazione valida; $confronto: NON superato (criterio non rispettato o riferimento malformato, causa in verifica-$SLURM_JOB_ID.json); non conforme -> $out"
     exit 3 ;;
  *) ledger_note failed "verifica CPU della ricetta $ricetta: preparazione non valida (uscita $code); $confronto: non eseguito; non conforme -> $out"
     exit 1 ;;
esac
