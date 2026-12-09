#!/usr/bin/env bash
# Integrazione della precisione mista nel trainer operativo (docs/SCHEDA_PILOTA_1.md §26.5), parti CPU del collaudo:
#   prepara   scripts/f1_precisione_mista.py integrazione-prepara: ricetta config/runs/c3-mm1-mista-collaudo.json uguale
#             a quella del 32194 salvo precisione, valutazioni e destinazione; preparazione ordinaria del trainer; stato
#             del passo 3.500 e registri del run 32194 verificati (sola lettura); registrazione della destinazione e
#             copia dello stato come ultimo checkpoint, con consumati.tsv e passi.jsonl fino al passo 3.500.
#             Poi: sbatch slurm/train.sbatch config/runs/c3-mm1-mista-collaudo.json (riprende dal passo 3.500).
#   confronto scripts/f1_precisione_mista.py integrazione-confronto: la destinazione dopo il training contro il
#             collaudo 32264 (passo 3.500 a parità di stato, minibatch e coda), precisione effettiva, sonda dei
#             prodotti, dtype nei checkpoint, tentativi e riprese.
# Uso: sbatch slurm/f1_precisione_mista_integrazione_cpu.sbatch prepara|confronto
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
fase="${1:?uso: sbatch slurm/f1_precisione_mista_integrazione_cpu.sbatch prepara|confronto}"
case "$fase" in prepara|confronto) ;; *) echo "fase $fase: attesa prepara o confronto" >&2; exit 2 ;; esac
(( $# == 1 )) || { echo "uso: sbatch slurm/f1_precisione_mista_integrazione_cpu.sbatch prepara|confronto" >&2; exit 2; }
source /home/lebone/vision_limite/config/paths.env
ricetta=config/runs/c3-mm1-mista-collaudo.json
export SEED=0 CONFIG_PATH="$ricetta"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$ricetta"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-precisione-mista"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
dest="$OUTPUT_ROOT/runs/c3-mm1-mista-collaudo"
out="$base/integrazione-${fase}-${SLURM_JOB_ID}"
if [[ "$fase" == prepara ]]; then
  args=(integrazione-prepara --ricetta "$ricetta" --checkpoint "$c3/checkpoint/passo-003500" --run "$c3" --out "$out")
else
  args=(integrazione-confronto --dest "$dest" --collaudo "$base/collaudo-32264/collaudo.json" --run "$c3" --out "$out")
fi
if srun "$RUN_PYTHON" -u -B scripts/f1_precisione_mista.py "${args[@]}"; then
  ledger_note ok "F1 precisione mista, integrazione nel trainer: $fase conforme -> $out"
else
  ledger_note failed "F1 precisione mista, integrazione nel trainer: $fase non conforme o interrotto -> $out"
  exit 1
fi
