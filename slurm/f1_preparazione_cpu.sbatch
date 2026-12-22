#!/usr/bin/env bash
# Prepara proiettore-1 per continuazione-1 e zero-1 (scheda del pilota, §11).
# Mix, lettura degli shard, separazione dal pilota e pacchetti ciechi con chiavi separate.
#SBATCH --job-name=lvl-f1-prep-cpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
[[ $# == 0 ]] || exit 2
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" TMPDIR="$CACHE_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$DATA_ROOT/f1"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

man="$DATA_ROOT/manifests/synth-v4-candidato-3"
sets="$DATA_ROOT/pilota-1/insiemi-1"
pkey="$DATA_ROOT/pilota-1/insiemi-1-chiave"
f1="$DATA_ROOT/f1/proiettore-1"
f1key="$DATA_ROOT/f1/proiettore-1-chiave"
if srun "$RUN_PYTHON" -u -B scripts/f1_mix.py prepara --manifest "$man" --insiemi "$sets" --chiave-pilota "$pkey" \
     --out "$f1" --chiave "$f1key"; then
  ledger_note ok "Preparazione proiettore-1: mix e pacchetti -> $f1, chiavi -> $f1key"
else
  ledger_note failed "Preparazione proiettore-1 fallita -> $f1"
  exit 1
fi
