#!/usr/bin/env bash
# Reiniezione riscalata in C e F (docs/SCHEDA_PILOTA_1.md §21), passo 3 di 3, CPU:
# 1. scripts/f1_architetture_diagnosi.py diagnosi --serie f1-architetture-2-rms: checkpoint del passo 12 di C e F del
#    collaudo RMS, sul campione registrato (config/diagnosi/f1-architetture-2-rami-campione.json), lo stesso percorso del
#    32131 (eval(), batch 1, forward completo senza cache, risposta di riferimento fissa), con tutti i rami accesi,
#    ripetuto, con un ramo spento alla volta e con tutti spenti; nello stesso job la NLL a tutti i rami accesi dei
#    checkpoint a somma diretta del 32113 -> outputs/f1-architetture-2-rms/diagnosi-<job>;
# 2. scripts/f1_reiniezione_rms.py confronto: la regola registrata nella scheda §21.4 contro la diagnosi 32131
#    -> outputs/f1-architetture-2-rms/confronto-<job>.
# Nessuna GPU, nessun ottimizzatore, nessun aggiornamento dei pesi; mix, checkpoint e riservato non si toccano.
# Uso: sbatch --dependency=afterok:<collaudo> slurm/f1_reiniezione_rms_diagnosi.sbatch <job del collaudo>
#SBATCH --job-name=lvl-f1rms-diag
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
: "${1:?job del collaudo RMS}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/diagnosi/f1-architetture-2-rami-campione.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
collaudo="$OUTPUT_ROOT/f1-architetture-2-rms/collaudo-$1"
diretto="$OUTPUT_ROOT/f1-architetture-2/collaudo-32113"
diag_diretta="$OUTPUT_ROOT/f1-architetture-2/diagnosi-rami/diagnosi-32131"
test -f "$collaudo/collaudo.json"
test -f "$diag_diretta/esempi.jsonl"
for x in C F; do
  test -f "$collaudo/trainer/$x/checkpoint/passo-000012/vl_adapter.safetensors"
  test -f "$diretto/trainer/$x/checkpoint/passo-000012/vl_adapter.safetensors"
done
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
out="$OUTPUT_ROOT/f1-architetture-2-rms/diagnosi-${SLURM_JOB_ID}"
if ! srun "$RUN_PYTHON" -u -B scripts/f1_architetture_diagnosi.py diagnosi --serie f1-architetture-2-rms \
     --configs config/runs --collaudo "$collaudo" --riproduci-diretto "$diretto" --campione "$CONFIG_PATH" \
     --dati "$DATA_ROOT/f1/mm-1" --chiavi "$DATA_ROOT/f1/mm-1-chiave" --out "$out"; then
  ledger_note failed "F1 reiniezione riscalata, diagnosi non conforme: $out"
  exit 1
fi
conf="$OUTPUT_ROOT/f1-architetture-2-rms/confronto-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_reiniezione_rms.py confronto --diretta "$diag_diretta" --rms "$out" \
     --collaudo "$collaudo" --campione "$CONFIG_PATH" --out "$conf"; then
  ledger_note ok "F1 reiniezione riscalata, diagnosi e confronto conformi: $out, $conf/confronto.json"
else
  ledger_note failed "F1 reiniezione riscalata, confronto non conforme: $conf"
  exit 1
fi
