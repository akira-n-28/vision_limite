#!/usr/bin/env bash
# Integrazione della precisione mista nel trainer operativo (docs/SCHEDA_PILOTA_1.md §26.5), parti CPU del collaudo:
#   prepara   scripts/f1_precisione_mista.py integrazione-prepara: ricetta config/runs/c3-mm1-mista-collaudo.json uguale
#             a quella del 32194 salvo precisione, valutazioni e destinazione; preparazione ordinaria del trainer; stato
#             del passo 3.500 e registri del run 32194 verificati (sola lettura); registrazione della destinazione e
#             copia dello stato come ultimo checkpoint, con consumati.tsv e passi.jsonl fino al passo 3.500.
#             Poi: sbatch slurm/train.sbatch config/runs/c3-mm1-mista-collaudo.json (riprende dal passo 3.500).
#   confronto scripts/f1_precisione_mista.py integrazione-confronto: la destinazione dopo il training contro il
#             collaudo 32264 (passo 3.500 a parità di stato, minibatch e coda), precisione effettiva, sonda dei
#             prodotti, dtype nei checkpoint, tentativi e riprese. Con una seconda ricetta (il run continuo dallo
#             stesso stato) anche la ripresa durante la valutazione del passo 3.501 contro quel run (--continuo).
#   Batch effettivo 32 (§26.6): con config/runs/c3-mm1-mista-b32a-collaudo.json, che dichiara
#   addestramento.esempi_per_microbatch, le stesse fasi preparano lo stato del passo 3.500 come passo 1.750 del piano a
#   32 e confrontano il passo 1.750 col B32A del 32264 sul gruppo S1 (senza --continuo).
# Uso: sbatch slurm/f1_precisione_mista_integrazione_cpu.sbatch prepara|confronto [ricetta [ricetta-del-run-continuo]]
#   ricetta: config/runs/c3-mm1-mista-collaudo.json se omessa; destinazione $OUTPUT_ROOT/runs/<nome del file>, come
#   nelle ricette del collaudo. Es. la ripresa: confronto config/runs/c3-mm1-mista-ripresa.json
#   config/runs/c3-mm1-mista-collaudo.json
# Uscite in $OUTPUT_ROOT/f1-precisione-mista/integrazione-<fase>-<job>; esce con 0 solo se tutto è conforme.
#SBATCH --job-name=lvl-pmista-integrazione
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
uso="uso: sbatch slurm/f1_precisione_mista_integrazione_cpu.sbatch prepara|confronto [ricetta [ricetta-del-run-continuo]]"
fase="${1:?$uso}"
case "$fase" in prepara|confronto) ;; *) echo "fase $fase: attesa prepara o confronto" >&2; exit 2 ;; esac
[[ $# -le 2 || ( $# -eq 3 && $1 == confronto ) ]] || { echo "$uso" >&2; exit 2; }
source /home/lebone/vision_limite/config/paths.env
ricetta="${2:-config/runs/c3-mm1-mista-collaudo.json}"
continuo="${3:-}"
for r in "$ricetta" ${continuo:+"$continuo"}; do
  [[ $r == config/runs/c3-mm1-mista-*.json ]] || { echo "ricetta $r: attesa config/runs/c3-mm1-mista-*.json" >&2; exit 2; }
done
export SEED=0 CONFIG_PATH="$ricetta"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$ricetta"
if [[ -n $continuo ]]; then test -f "$continuo"; fi
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-precisione-mista"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
dest="$OUTPUT_ROOT/runs/$(basename "$ricetta" .json)"
out="$base/integrazione-${fase}-${SLURM_JOB_ID}"
if [[ "$fase" == prepara ]]; then
  args=(integrazione-prepara --ricetta "$ricetta" --checkpoint "$c3/checkpoint/passo-003500" --run "$c3" --out "$out")
else
  args=(integrazione-confronto --dest "$dest" --collaudo "$base/collaudo-32264/collaudo.json" --run "$c3" --out "$out")
  if [[ -n $continuo ]]; then args+=(--continuo "$OUTPUT_ROOT/runs/$(basename "$continuo" .json)"); fi
fi
echo "ricetta $ricetta -> $dest${continuo:+; run continuo $continuo}"
if srun "$RUN_PYTHON" -u -B scripts/f1_precisione_mista.py "${args[@]}"; then
  ledger_note ok "F1 precisione mista, integrazione nel trainer: $fase di $ricetta${continuo:+ contro $continuo} conforme -> $out"
else
  ledger_note failed "F1 precisione mista, integrazione nel trainer: $fase di $ricetta${continuo:+ contro $continuo} non conforme o interrotto -> $out"
  exit 1
fi
