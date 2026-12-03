#!/usr/bin/env bash
# Verifica di un'evidenza pHash della decontaminazione (rapporti/verifiche-indipendenti-*), job CPU:
# scripts/pannello_voce.py ritrova l'immagine della voce di pannello-v3 coi lettori dell'indice (pHash e sha256 dei
# pixel controllati) e la confronta con l'immagine del progetto; uscita senza testi del benchmark.
#   sbatch --parsable slurm/pannello_voce_cpu.sbatch VOCE IMMAGINE [CONFRONTO...]
#   VOCE = benchmark/elemento (per esempio dynamath/sample9-00000-of-00009:285), percorsi relativi al progetto
#   -> outputs/pannello-voce/<job>/ (voce.png, confronto.json).
# Nessuna GPU.
#SBATCH --job-name=lvl-pannello-voce
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
: "${2:?uso: pannello_voce_cpu.sbatch VOCE IMMAGINE [CONFRONTO...]}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-  # nessuna estrazione casuale, nessuna config
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$OUTPUT_ROOT/pannello-voce"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
voce="$1" immagine="$2"
shift 2
if ! srun "$RUN_PYTHON" -B tests/test_pannello_voce.py; then
  ledger_note failed "pannello-voce: test fallito"
  exit 1
fi
out="$OUTPUT_ROOT/pannello-voce/$SLURM_JOB_ID"
if srun "$RUN_PYTHON" -u -B scripts/pannello_voce.py --pannello "$PROJECT_ROOT/data/decontam/pannello-v3" \
    --voce "$voce" --immagine "$immagine" --uscita "$out" --confronto "$@"; then
  ledger_note ok "pannello-voce: $voce confrontata con $immagine -> $out"
else
  ledger_note failed "pannello-voce: $voce non ritrovata o non conforme -> $out"
  exit 1
fi
