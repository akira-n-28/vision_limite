#!/usr/bin/env bash
# Accettazione dell'ingresso unico del training sugli asset completi: scripts/ricetta_accettazione.py esegue la verifica
# CPU della ricetta (scripts/pilota1_addestramento.py ricetta ... --verifica, che si ferma prima di CUDA) cinque volte,
# ognuna col criterio di confronto esplicito: ricetta di riferimento del run 32194 contro il suo consumati.tsv col
# criterio coppie (ogni coppia passo-ID, 57.676 esposizioni, 3.605 lotti, ultimo da 12, sequenza, manifest di mm-1 e
# adapter iniziale; uscita 0); copia col solo batch 8 col criterio sequenza (stesso corpus, stessi ID nello stesso
# ordine, confini diversi, 7.210 lotti, ultimo da 4; uscita 0); i due criteri scambiati (preparazione valida, criterio
# non rispettato, uscita 3); copia col solo digest del corpus errato (preparazione non valida, uscita 1). Nessun modello,
# nessuna GPU; il riservato non si tocca. Uscite in $OUTPUT_ROOT/ricette-verifica/accettazione-<job>.
# Uso: sbatch slurm/ricetta_accettazione_cpu.sbatch
#SBATCH --job-name=lvl-ricetta-acc
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=- CONFIG_PATH=config/runs/c3-mm1-riferimento-32194.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
consumati="$OUTPUT_ROOT/f1-architetture-3/run/C/consumati.tsv"
test -f "$CONFIG_PATH"
test -f "$consumati"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/ricette-verifica"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/ricette-verifica/accettazione-$SLURM_JOB_ID"
if srun "$RUN_PYTHON" -u -B scripts/ricetta_accettazione.py --ricetta "$CONFIG_PATH" --consumati "$consumati" --out "$out"; then
  ledger_note ok "ingresso unico del training, accettazione CPU conforme: riferimento 32194 col criterio coppie rispettato, batch 8 col criterio sequenza rispettato, criteri scambiati non rispettati con uscita 3, digest errato con preparazione non valida -> $out/accettazione.json"
else
  ledger_note failed "ingresso unico del training, accettazione CPU non conforme -> $out/accettazione.json"
  exit 1
fi
