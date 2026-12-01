#!/usr/bin/env bash
# Preparazione CPU del primo run F1 (docs/SCHEDA_PILOTA_1.md §11):
# 1. test: mix, correttore e trainer F1, trainer e correttore del pilota (bloccanti); manifest e politica delle domande
#    dei sintetici (informativi, l'esito va nel log e nel ledger);
# 2. mix dal manifest synth-v4-candidato-3 (scripts/f1_mix.py prepara): una scena per gruppo, una domanda per scena,
#    lettura vera degli shard col filtro del manifest, separazione dallo sviluppo e dal riservato del pilota, pacchetti
#    di valutazione ciechi, chiavi a parte;
# 3. verifica del percorso reale (scripts/f1_percorso_cpu.py --passo-reale): selezione contro il manifest, trainer sulla
#    selezione vera, pacchetti, ripresa delle valutazioni, un passo del modello reale su CPU.
# Nessuna GPU, nessun training; il riservato del pilota resta chiuso. Uscite in data/f1/proiettore-1 (dati),
# data/f1/proiettore-1-chiave (chiavi) e outputs/f1-proiettore-1/percorso-<job>.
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
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-proiettore-1-siglip2.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" TMPDIR="$CACHE_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$OUTPUT_ROOT/f1-proiettore-1" "$DATA_ROOT/f1"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

man="$DATA_ROOT/manifests/synth-v4-candidato-3"
sets="$DATA_ROOT/pilota-1/insiemi-1"
pkey="$DATA_ROOT/pilota-1/insiemi-1-chiave"
f1="$DATA_ROOT/f1/proiettore-1"
f1key="$DATA_ROOT/f1/proiettore-1-chiave"
out="$OUTPUT_ROOT/f1-proiettore-1/percorso-${SLURM_JOB_ID}"
for t in tests/test_f1_mix.py tests/test_pilota1_addestramento.py tests/test_pilota1_correttore.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1, preparazione CPU: $t fallito, mix non preparato"
    exit 1
  fi
done
info=""
for t in tests/test_manifest.py tests/test_synth_policy.py; do  # informativi: dipendono da dati e snapshot del cluster
  if srun "$RUN_PYTHON" -B "$t"; then info="$info $t:ok"; else info="$info $t:FALLITO"; fi
done
echo "test informativi:$info"
if ! srun "$RUN_PYTHON" -u -B scripts/f1_mix.py prepara --manifest "$man" --insiemi "$sets" --chiave-pilota "$pkey" \
     --out "$f1" --chiave "$f1key"; then
  ledger_note failed "F1, preparazione CPU: mix non conforme -> $f1"
  exit 1
fi
if srun "$RUN_PYTHON" -u -B scripts/f1_percorso_cpu.py --dati "$f1" --chiave "$f1key" --manifest "$man" --insiemi "$sets" \
     --config "$CONFIG_PATH" --out "$out" --passo-reale; then
  ledger_note ok "F1, preparazione CPU: test superati (informativi:$info), mix preparato e verificato -> $f1; percorso reale verificato -> $out"
else
  ledger_note failed "F1, preparazione CPU: verifica del percorso non conforme -> $out"
  exit 1
fi
