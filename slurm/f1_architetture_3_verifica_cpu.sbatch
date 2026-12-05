#!/usr/bin/env bash
# Norm dei rami dopo il 2×2 in C e F (docs/SCHEDA_PILOTA_1.md §23), CPU prima del collaudo e dei run:
# scripts/f1_architetture_3.py verifica: config e pesi iniziali registrati in limite_vl.f1_selezione_3, config uguali
# alle storiche salvo formato, norma_rami e inizializzazione, mix e ordine (57.676 esposizioni, 3.605 passi, uguali ai
# consumati dei run 32166 e 32169), ID degli ingressi uguali alle chiavi, ingressi della latenza, predizioni e checkpoint
# storici registrati, punteggio 32171 riprodotto esattamente (punteggi, IC95, F − C del §22.10, coordinate 123 e 89 su
# 150) e regola fra le finaliste su tre scenari noti. Esce con 0 solo se tutto è conforme: il collaudo GPU parte con
# afterok su questo job. Il riservato resta chiuso.
# Uso: sbatch slurm/f1_architetture_3_verifica_cpu.sbatch. Uscite in outputs/f1-architetture-3/verifica-<job>.
#SBATCH --job-name=lvl-f1a3-verifica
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
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-architetture-3"
out="$base/verifica-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_3.py verifica --dati "$DATA_ROOT/f1/mm-1" \
     --chiave "$DATA_ROOT/f1/mm-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --iniziale "$base/iniziale" --runs "$base/run" \
     --storici "$OUTPUT_ROOT/f1-architetture-2/run" --campione-latenza config/diagnosi/f1-architetture-2-rami-campione.json \
     --punteggio-32171 "$OUTPUT_ROOT/f1-architetture-2/punteggio-32171/punteggi.json" --out "$out"; then
  ledger_note ok "F1 norm dei rami dopo il 2x2, verifica CPU conforme (config, pesi, ID, storici, 32171 riprodotto) -> $out/verifica.json"
else
  ledger_note failed "F1 norm dei rami dopo il 2x2, verifica CPU non conforme -> $out"
  exit 1
fi
