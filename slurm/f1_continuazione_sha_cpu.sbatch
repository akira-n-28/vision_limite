#!/usr/bin/env bash
# sha256 dei file del checkpoint finale del primo run F1 (job 31949, passo 3080), da cui partono i due rami della
# continuazione (docs/SCHEDA_PILOTA_1.md §12): lo sha256 di vl_adapter.safetensors va nelle config limite-vl-f1/2
# (inizializzazione.adapter_sha256). Solo lettura. Uscita in outputs/f1-continuazione-1/checkpoint-3080-<job>.sha256.
#SBATCH --job-name=lvl-f1c-sha
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
source slurm/prologue.sh
lagrange_prologue cpu
ck="$OUTPUT_ROOT/f1-proiettore-1/run/checkpoint/passo-003080"
out="$OUTPUT_ROOT/f1-continuazione-1/checkpoint-3080-${SLURM_JOB_ID}.sha256"
mkdir -p "$OUTPUT_ROOT/f1-continuazione-1"
test ! -e "$out"
if (cd "$ck" && sha256sum vl_adapter.safetensors vl_config.json stato.pt) > "$out"; then
  cat "$out"
  ledger_note ok "F1, continuazione: sha256 del checkpoint 3080 del run 31949 -> $out"
else
  ledger_note failed "F1, continuazione: sha256 del checkpoint 3080 non calcolato"
  exit 1
fi
