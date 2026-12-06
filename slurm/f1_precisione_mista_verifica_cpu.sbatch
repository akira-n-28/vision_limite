#!/usr/bin/env bash
# Precisione mista e batch per i training di C3 (docs/SCHEDA_PILOTA_1.md §26), CPU prima del collaudo GPU: verifiche
# mirate (protocollo, prodotti bf16 dei proiettori con pesi master float32, esami dei dtype degli operatori, microbatch
# e accumulo 2×16) più i test dei moduli riusati (lista della verifica 32241) senza i collaudi simulati da capo a fondo
# (LIMITE_SALTA_COLLAUDI_SIMULATI=1, indicazione di Davide: architetture, RMS e serie 3, annidati fra loro, e quello
# del §26, già superato sul Mac); poi scripts/f1_precisione_mista.py verifica:
# config di C3, stato del passo 3.500 del run 32194 (sha256 della verifica 32241), minibatch del run uguali a
# consumati.tsv e passi.jsonl, minibatch 3.500-3.507 uguali a quelli della verifica 32241, gruppi lunghi ricalcolati e
# uguali ai registrati (gruppi.json, scritto qui prima del job GPU), letture su scenari noti. Esce con 0 solo se tutto è
# conforme. Solo minibatch di training; il riservato resta chiuso.
# Uso: sbatch slurm/f1_precisione_mista_verifica_cpu.sbatch. Uscite in outputs/f1-precisione-mista/verifica-<job>.
#SBATCH --job-name=lvl-pmista-verifica
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-3-C.json
export LIMITE_SALTA_COLLAUDI_SIMULATI=1
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-precisione-mista"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-precisione-mista"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
for t in tests/test_f1_precisione_mista.py tests/test_f1_efficienza.py tests/test_f1_encoder_bf16.py \
         tests/test_f1_architetture_3.py tests/test_f1_architetture.py tests/test_f1_reiniezione_rms.py \
         tests/test_pilota1_addestramento.py tests/test_encoder_order.py tests/test_f1_architetture_diagnosi.py \
         tests/test_f1_livello.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 precisione mista di C3, verifica: $t fallito"
    exit 1
  fi
done
out="$base/verifica-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_precisione_mista.py verifica --checkpoint "$c3/checkpoint/passo-003500" \
     --verifica-32241 "$OUTPUT_ROOT/f1-efficienza/verifica-32241/verifica.json" --dati "$DATA_ROOT/f1/mm-1" \
     --run "$c3" --out "$out"; then
  ledger_note ok "F1 precisione mista di C3, verifica CPU conforme (test, stato 3.500, minibatch, gruppi lunghi) -> $out/verifica.json"
else
  ledger_note failed "F1 precisione mista di C3, verifica CPU non conforme -> $out"
  exit 1
fi
