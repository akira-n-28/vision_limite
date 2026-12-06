#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25), CPU prima dei job GPU: test del protocollo, delle matrici bf16 dei
# proiettori, della loss sulle posizioni supervisionate e dei moduli riusati, poi scripts/f1_efficienza.py verifica:
# adapter del passo 3.605 del 32194, config della condizione BF16 del 32238, uscite BF16 archiviate dal 32238 e
# punteggio 32240 riprodotto da quelle, campione della latenza, campione del batching (scritto qui, prima dei job
# GPU), stato del passo 3.500 e minibatch 3.500-3.507 uguali a consumati.tsv del run, letture su scenari noti.
# Esce con 0 solo se tutto è conforme. Il riservato resta chiuso.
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
arch="$OUTPUT_ROOT/f1-encoder-bf16/inferenza-32238/BF16/predizioni"
camp=config/diagnosi/f1-architetture-2-rami-campione.json
for t in tests/test_f1_efficienza.py tests/test_f1_encoder_bf16.py tests/test_f1_architetture_3.py \
         tests/test_f1_architetture.py tests/test_f1_reiniezione_rms.py tests/test_pilota1_addestramento.py \
         tests/test_encoder_order.py tests/test_f1_architetture_diagnosi.py tests/test_f1_livello.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 efficienza di C3, verifica: $t fallito"
    exit 1
  fi
done
out="$base/verifica-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py verifica --checkpoint "$c3/checkpoint/passo-003605" \
     --archivio "$arch" --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --campione-latenza "$camp" \
     --chiave "$DATA_ROOT/f1/mm-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --punteggio-32240 "$OUTPUT_ROOT/f1-encoder-bf16/punteggio-32240/punteggi.json" \
     --checkpoint-loss "$c3/checkpoint/passo-003500" --run "$c3" --out "$out"; then
  ledger_note ok "F1 efficienza di C3, verifica CPU conforme (test, checkpoint, archivio 32238, 32240 riprodotto, campioni, minibatch) -> $out/verifica.json"
else
  ledger_note failed "F1 efficienza di C3, verifica CPU non conforme -> $out"
  exit 1
fi
