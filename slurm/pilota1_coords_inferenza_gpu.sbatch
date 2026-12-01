#!/usr/bin/env bash
# Esperimento di sola inferenza sulle coordinate (docs/SCHEDA_PILOTA_1.md §10.3), passo 2 su GPU: SigLIP2, run 31912,
# checkpoint passo-000675, sulle 300 immagini del punto evidenziato e sulle 300 dei numeri ingranditi
# (predici --pacchetto: solo immagine e domanda, risoluzione nativa, prefill del contratto, greedy, batch 1, al massimo
# 32 token nuovi). Controllo del percorso: le prime 20 immagini originali del pacchetto, nell'ordine mescolato, si
# rigenerano dal checkpoint per confrontarle con le predizioni del run. Nessun addestramento; il riservato resta chiuso.
# Uso: sbatch slurm/pilota1_coords_inferenza_gpu.sbatch <cartella delle varianti>.
# Uscita in outputs/pilota1-coords-varianti/inferenza-<job>.
#SBATCH --job-name=lvl-p1-coords-gpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
var="${1:?cartella delle varianti}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

run="$OUTPUT_ROOT/pilota1-confronto-1/siglip2"
out="$OUTPUT_ROOT/pilota1-coords-varianti/inferenza-${SLURM_JOB_ID}"
mkdir -p "$out"
head -n 20 "$var/originale/ingressi.jsonl" | grep -o '"id": "[^"]*"' | cut -d'"' -f4 > "$out/controllo-id.txt"
test "$(wc -l < "$out/controllo-id.txt")" -eq 20
ok=1
for c in evidenziato numeri; do
  srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py predici --run "$run" --checkpoint passo-000675 \
    --pacchetto "$var/$c" --generazione-batch 1 --out "$out/predizioni-$c.jsonl" || ok=0
done
srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py predici --run "$run" --checkpoint passo-000675 \
  --pacchetto "$var/originale" --solo-id "$out/controllo-id.txt" --generazione-batch 1 \
  --out "$out/predizioni-controllo-originale.jsonl" || ok=0
if [ "$ok" = 1 ]; then
  ledger_note ok "pilota 1, coordinate: 600 predizioni di SigLIP2 (passo 675) sulle varianti e 20 di controllo sull'originale -> $out"
else
  ledger_note failed "pilota 1, coordinate: inferenza sulle varianti non conforme -> $out"
  exit 1
fi
