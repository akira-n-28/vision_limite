#!/usr/bin/env bash
# Valutazione CPU di un run del trainer, dopo il training: scripts/f1_punteggio.py (limite_vl.valutazione_run) su tutti
# i passi di valutazione previsti dalla config del run, con le chiavi verificate coi manifest registrati dal run. Il
# launcher fissa solo risorse, ambiente e provenienza; run, chiavi e destinazione arrivano come argomenti, passati allo
# script così come sono. Il riservato resta chiuso.
# Uso:
#   sbatch slurm/evaluate.sbatch <run> --chiave <chiavi del corpus> [--chiave-pilota <chiave degli insiemi>] \
#     [--out <cartella nuova>] [--corpus <cartella>] [--insiemi <cartella>]
# Esempio (C3/mm-1, job 32194):
#   sbatch slurm/evaluate.sbatch "$OUTPUT_ROOT/f1-architetture-3/run/C" --chiave "$DATA_ROOT/f1/mm-1-chiave" \
#     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave"
# Senza --out le uscite vanno in $OUTPUT_ROOT/valutazioni/<nome del run>-<job>: valutazione.json e per_id.jsonl.
# Uscita 0 valutazione completa, 3 risultati parziali (cause in valutazione.json), 1 errore; 2 argomenti mancanti.
#SBATCH --job-name=lvl-valutazione
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
uso="uso: sbatch slurm/evaluate.sbatch <run> --chiave <chiavi> [--chiave-pilota <chiave>] [--out <cartella>]"
(( $# >= 1 )) && [[ -n $1 ]] || { printf 'argomenti non validi: manca il run\n%s\n' "$uso" >&2; exit 2; }
run=$1
shift
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
[[ -f $run/config.json ]] || { echo "$run: config.json assente, non è la cartella di un run" >&2; exit 2; }
export SEED=- CONFIG_PATH="$run/config.json"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

set +e
srun "$RUN_PYTHON" -u -B scripts/f1_punteggio.py --run "$run" "$@"
code=$?
set -e
case $code in
  0) ledger_note ok "valutazione del run $run: completa (scripts/f1_punteggio.py $*)" ;;
  3) ledger_note failed "valutazione del run $run: parziale, cause in valutazione.json (scripts/f1_punteggio.py $*)"
     exit 3 ;;
  *) ledger_note failed "valutazione del run $run non riuscita (uscita $code; scripts/f1_punteggio.py $*)"
     exit 1 ;;
esac
