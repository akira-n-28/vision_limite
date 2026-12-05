#!/usr/bin/env bash
# Norm dei rami dopo il 2×2 in C e F (docs/SCHEDA_PILOTA_1.md §23), CPU prima delle config: test della norm dopo il 2×2
# (tests/test_f1_architetture_3.py: modello, quattro patch, ricarica, formato limite-vl-f1/6, pesi iniziali, collaudo e
# punteggio finti) e regressioni dei moduli toccati, poi scripts/f1_architetture_3.py inizializza: pesi iniziali della
# serie f1-architetture-3 dai pesi del passo zero del job 32112 (tensori compatibili copiati con lo stesso digest, γ = 1
# e β = 0 di block_norm da 4.608 elementi). Nessuna GPU; mix, checkpoint storici e riservato non si toccano.
# Uso: sbatch slurm/f1_architetture_3_prep_cpu.sbatch. Uscite in outputs/f1-architetture-3/iniziale{,.json}.
#SBATCH --job-name=lvl-f1a3-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-2-rms-C.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-architetture-3"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_f1_architetture_3.py tests/test_f1_reiniezione_rms.py tests/test_f1_architetture.py \
         tests/test_f1_architetture_selezione.py tests/test_f1_architetture_diagnosi.py tests/test_pilota1_addestramento.py \
         tests/test_f1_ottimizzatore.py tests/test_pilota1_minibatch.py tests/test_f1_livello.py tests/test_encoder_order.py \
         tests/test_pilota1_collaudo.py tests/test_f1_mm.py tests/test_f1_continuazione_collaudo.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 norm dei rami dopo il 2x2, preparazione: $t fallito"
    exit 1
  fi
done
out="$OUTPUT_ROOT/f1-architetture-3/iniziale"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_3.py inizializza --configs config/runs \
     --precedenti "$OUTPUT_ROOT/f1-architetture-2/iniziale" --out "$out"; then
  ledger_note ok "F1 norm dei rami dopo il 2x2, preparazione CPU: test superati, pesi iniziali di C e F conformi -> $out.json"
else
  ledger_note failed "F1 norm dei rami dopo il 2x2, preparazione CPU: pesi iniziali non conformi -> $out.json"
  exit 1
fi
