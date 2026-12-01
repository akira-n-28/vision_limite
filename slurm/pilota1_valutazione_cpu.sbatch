#!/usr/bin/env bash
# Valutazione CPU del confronto del pilota 1 sullo sviluppo (docs/SCHEDA_PILOTA_1.md §8): punteggio delle predizioni dei
# tre run (immagini reali e bianche), di T0 e di T1 con la chiave dello sviluppo e le coppie segnalate, poi la tabella
# comparativa (scripts/pilota1_tabella.py). Il riservato resta chiuso.
# Uso: sbatch slurm/pilota1_valutazione_cpu.sbatch <cartella t0> <cartella t1>. Uscite in
# outputs/pilota1-confronto-1/valutazione-<job>.
#SBATCH --job-name=lvl-p1-valutazione
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
t0="${1:?cartella di T0}"
t1="${2:?cartella di T1}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

sets="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
root="$OUTPUT_ROOT/pilota1-confronto-1"
out="$root/valutazione-${SLURM_JOB_ID}"
mkdir -p "$out/punteggi"
args=()
score() {  # nome, predizioni
  srun "$RUN_PYTHON" -u -B scripts/pilota1_punteggio.py --chiave "$key" --insieme sviluppo --coppie "$sets/coppie.jsonl" \
    --predizioni "$2" --out "$out/punteggi/$1.json"
  args+=(--punteggio "${1/__//}=$out/punteggi/$1.json")
}
score t0__maggioranza "$t0/predizioni-t0-maggioranza.jsonl"
score t0__per_domanda "$t0/predizioni-t0-per_domanda.jsonl"
score t1 "$t1/predizioni-t1.jsonl"
for enc in siglip2 kanana-medium kanana-tiny; do
  run="$root/$enc"
  score "${enc}__reale" "$run/predizioni/sviluppo-passo-000675.jsonl"
  score "${enc}__neutre" "$run/predizioni/sviluppo-neutre-passo-000675.jsonl"
  args+=(--run "$enc=$run")
done
jobs=$(cat "$root"/*/esito-*.json | grep -o '"job_id": "[0-9]*"' | grep -o '[0-9]*' | sort -u | paste -sd, -)
sacct -j "$jobs" --format=JobID,State,Elapsed -P -n > "$out/sacct.txt" 2>/dev/null || true
if srun "$RUN_PYTHON" -u -B scripts/pilota1_tabella.py "${args[@]}" --sacct "$out/sacct.txt" --out "$out/tabella"; then
  ledger_note ok "pilota 1, valutazione sullo sviluppo dei tre run, T0, T1 e T2 -> $out/tabella"
else
  ledger_note failed "pilota 1, valutazione sullo sviluppo: tabella non prodotta -> $out"
  exit 1
fi
