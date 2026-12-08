#!/usr/bin/env bash
# Coda di padding del collator su H100 (docs/SCHEDA_PILOTA_1.md §27), CPU prima del collaudo o della diagnosi GPU
# (§27.2): test mirati (tests/test_f1_coda.py col suo collaudo e la sua diagnosi finti, già superati sul Mac; coda del collator, adapter e TF32; protocollo
# del §26 riusato; trainer F1; test_vl_data resta fuori perché cerca gli shard di LLaVA-Pretrain, assenti dal cluster)
# senza i collaudi simulati storici annidati (LIMITE_SALTA_COLLAUDI_SIMULATI=1 solo per quelli, indicazione di Davide);
# poi scripts/f1_coda.py verifica: config di C3, stato del passo 3.500 del run 32194, verifica 32263 registrata,
# minibatch 3.500-3.507 ricostruiti come nel trainer e uguali a consumati.tsv, passi.jsonl e verifica 32263, righe entro
# la finestra di 1.024, regola delle code contro il PackedCollator corrente, letture su scenari noti (lotti.json, scritto
# qui prima del job GPU). Esce con 0 solo se tutto è conforme. Solo minibatch di training; il riservato resta chiuso.
# Uso: sbatch slurm/f1_coda_verifica_cpu.sbatch. Uscite in outputs/f1-coda/verifica-<job>.
#SBATCH --job-name=lvl-coda-verifica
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
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-coda"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-coda"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
if ! srun "$RUN_PYTHON" -B tests/test_f1_coda.py; then
  ledger_note failed "F1 coda del collator, verifica: tests/test_f1_coda.py fallito"
  exit 1
fi
for t in tests/test_adapter_tf32_coda.py tests/test_f1_precisione_mista.py tests/test_pilota1_addestramento.py; do
  if ! LIMITE_SALTA_COLLAUDI_SIMULATI=1 srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 coda del collator, verifica: $t fallito"
    exit 1
  fi
done
out="$base/verifica-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_coda.py verifica --checkpoint "$c3/checkpoint/passo-003500" \
     --verifica-32263 "$OUTPUT_ROOT/f1-precisione-mista/verifica-32263" --dati "$DATA_ROOT/f1/mm-1" \
     --run "$c3" --out "$out"; then
  ledger_note ok "F1 coda del collator, verifica CPU conforme (test, stato 3.500, minibatch, regola delle code) -> $out/verifica.json"
else
  ledger_note failed "F1 coda del collator, verifica CPU non conforme -> $out"
  exit 1
fi
