#!/usr/bin/env bash
# Censimento delle conversioni in RGB, rgb-su-bianco/1 (to_rgb_v1) contro /2 (to_rgb corrente), immagine per immagine
# (scripts/censimento_rgb.py; rapporto correzioni-revisione-0512c18-50b1afa):
# - mix F1 mm-1 di C3: png/addestramento.tar e immagini.tar dei pacchetti di valutazione;
# - pannello-v3 riletto dagli snapshot coi lettori di panel_index.py, con la copertura esatta dell'indice del job 30469
#   (sha256 di index.json controllato qui);
# - PixMo-Cap: modi registrati dall'inventario del job 30813 (gli originali non sono più sul cluster).
# Job solo CPU: dati, snapshot, indice e inventario in sola lettura, uscite in una cartella nuova. Prima i test
# mirati: se falliscono non si legge nulla. Esce con 0 se tutto è stato letto e la copertura del pannello è esatta;
# le immagini diverse sono il risultato, non un errore.
# Uso: sbatch slurm/censimento_rgb_cpu.sbatch. Uscite in outputs/censimento-rgb/<job>.
#SBATCH --job-name=lvl-censimento-rgb
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/censimento-rgb"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_censimento_rgb.py tests/test_to_rgb.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "censimento RGB: $t fallito, nessun dato letto"
    exit 1
  fi
done
INDICE="$DATA_ROOT/decontam/pannello-v3/index.json"
INDICE_SHA256=02fb3cbfc36cbfd17bba92e4511c18a5760d330bc0145855fff2e7aa5130d127  # job 30469
INVENTARIO="$OUTPUT_ROOT/pixmo_inventory/completo-1/inventario/records.jsonl.gz"  # job 30813
sha=$(sha256sum "$INDICE" | cut -d' ' -f1)
if [[ $sha != "$INDICE_SHA256" ]]; then
  ledger_note failed "censimento RGB: index.json di pannello-v3 con sha256 $sha, atteso $INDICE_SHA256"
  exit 1
fi
echo "index.json di pannello-v3: sha256 $sha (job 30469)"
sha256sum "$INVENTARIO"
out="$OUTPUT_ROOT/censimento-rgb/${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/censimento_rgb.py --out "$out" --mm1 "$DATA_ROOT/f1/mm-1" --indice "$INDICE" \
     --pixmo-inventario "$INVENTARIO" --workers "${SLURM_CPUS_PER_TASK:-1}"; then
  ledger_note ok "censimento RGB /1 contro /2 (mm-1, pannello-v3 con copertura dell'indice, inventario PixMo) -> $out/censimento.json"
else
  ledger_note failed "censimento RGB non conforme o interrotto -> $out"
  exit 1
fi
