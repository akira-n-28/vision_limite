#!/usr/bin/env bash
# Mix F1 multimodale (docs/SCHEDA_PILOTA_1.md §17): riproducibilità della preparazione. Confronta gli sha256 delle uscite
# parziali del job 32091 (data/f1/mm-1-fallito-32091, fermato dopo selezione, ordine, PNG e pacchetti) con quelle del
# job 32093 (data/f1/mm-1, conforme): assegnazione, selezione, ordine e tar dei PNG di training devono coincidere byte
# per byte; i pacchetti hanno ID opachi estratti a caso a ogni preparazione e non si confrontano.
# -> outputs/f1-mm-1/riproducibilita-<job>.tsv. Nessuna GPU.
#SBATCH --job-name=lvl-f1mm-ripr
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
source slurm/prologue.sh
lagrange_prologue cpu
mkdir -p "$OUTPUT_ROOT/f1-mm-1"
out="$OUTPUT_ROOT/f1-mm-1/riproducibilita-${SLURM_JOB_ID}.tsv"
a="$DATA_ROOT/f1/mm-1-fallito-32091"
b="$DATA_ROOT/f1/mm-1"
printf 'file\tsha256_32091\tsha256_32093\tuguali\n' > "$out"
diversi=0
for f in assegnazione.json.gz selezione.jsonl ordine.tsv png/addestramento.tar; do
  ha=$(sha256sum "$a/$f" | cut -d' ' -f1)
  hb=$(sha256sum "$b/$f" | cut -d' ' -f1)
  [ "$ha" = "$hb" ] && u=sì || { u=no; diversi=$((diversi + 1)); }
  printf '%s\t%s\t%s\t%s\n' "$f" "$ha" "$hb" "$u" >> "$out"
done
cat "$out"
if [ "$diversi" -eq 0 ]; then
  ledger_note ok "mix F1 multimodale, riproducibilità: assegnazione, selezione, ordine e PNG di training del 32091 uguali al 32093 -> $out"
else
  ledger_note failed "mix F1 multimodale, riproducibilità: $diversi file diversi fra 32091 e 32093 -> $out"
  exit 1
fi
