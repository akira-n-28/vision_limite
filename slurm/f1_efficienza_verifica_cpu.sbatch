#!/usr/bin/env bash
# Loss sulle posizioni supervisionate di C3 (docs/SCHEDA_PILOTA_1.md §§25.2 e 25.5), CPU prima dei job GPU: test della
# loss, del trainer e di C3, poi scripts/f1_efficienza.py verifica: config di training registrata di C3 (encoder FP32),
# stato del passo 3.500 del run 32194 e minibatch 3.500-3.507 uguali a consumati.tsv e passi.jsonl del run, letture su
# scenari noti.
# Esce con 0 solo se tutto è conforme.
# Uso: sbatch slurm/f1_efficienza_verifica_cpu.sbatch. Uscite in outputs/f1-efficienza/verifica-<job>.
#SBATCH --job-name=lvl-effic-verifica
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-3-C.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-efficienza"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-efficienza"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
for t in tests/test_f1_efficienza.py tests/test_pilota1_addestramento.py tests/test_f1_architetture_3.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 efficienza di C3, verifica: $t fallito"
    exit 1
  fi
done
out="$base/verifica-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py verifica --dati "$DATA_ROOT/f1/mm-1" \
     --checkpoint-loss "$c3/checkpoint/passo-003500" --run "$c3" --out "$out"; then
  ledger_note ok "F1 efficienza di C3, verifica CPU conforme (test, config di training, stato del passo 3.500, minibatch 3.500-3.507) -> $out/verifica.json"
else
  ledger_note failed "F1 efficienza di C3, verifica CPU non conforme -> $out"
  exit 1
fi
