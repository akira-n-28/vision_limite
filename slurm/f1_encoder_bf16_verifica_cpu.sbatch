#!/usr/bin/env bash
# Encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24), CPU prima dei job GPU: test del protocollo,
# del confine float32 fra encoder e proiettori e dei moduli riusati, poi scripts/f1_encoder_bf16.py verifica: adapter
# del passo 3.605 del run 32194 registrato, config di C3 registrata e BF16 diversa solo per vision_precision, predizioni
# archiviate registrate, ID degli ingressi uguali alle chiavi e all'archivio, punteggio 32224 di C3 riprodotto
# esattamente dalle predizioni archiviate, campione della latenza, lettura su scenari noti. Esce con 0 solo se tutto è
# conforme: il collaudo GPU parte con afterok su questo job. Il riservato resta chiuso.
# Uso: sbatch slurm/f1_encoder_bf16_verifica_cpu.sbatch. Uscite in outputs/f1-encoder-bf16/verifica-<job>.
#SBATCH --job-name=lvl-encbf16-verifica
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
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-encoder-bf16"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_f1_encoder_bf16.py tests/test_f1_architetture_3.py tests/test_f1_architetture.py \
         tests/test_f1_reiniezione_rms.py tests/test_pilota1_addestramento.py tests/test_encoder_order.py \
         tests/test_f1_architetture_diagnosi.py tests/test_f1_livello.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 encoder BF16 su C3, verifica: $t fallito"
    exit 1
  fi
done
base="$OUTPUT_ROOT/f1-encoder-bf16"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
out="$base/verifica-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_encoder_bf16.py verifica --checkpoint "$c3/checkpoint/passo-003605" \
     --archivio "$c3/predizioni" --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --campione-latenza config/diagnosi/f1-architetture-2-rami-campione.json --chiave "$DATA_ROOT/f1/mm-1-chiave" \
     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --punteggio-32224 "$OUTPUT_ROOT/f1-architetture-3/punteggio-32224/punteggi.json" --out "$out"; then
  ledger_note ok "F1 encoder BF16 su C3, verifica CPU conforme (test, checkpoint, config, archivio, 32224 riprodotto) -> $out/verifica.json"
else
  ledger_note failed "F1 encoder BF16 su C3, verifica CPU non conforme -> $out"
  exit 1
fi
