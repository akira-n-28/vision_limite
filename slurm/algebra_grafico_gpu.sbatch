#!/usr/bin/env bash
# Pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28), job GPU: C3 al passo 3.605 (run 32194, sola lettura,
# encoder SigLIP2 BF16 e proiettori FP32) nelle condizioni figura e neutra e Violetto congelato nella condizione
# trascritta, greedy a batch 1 col contratto f1-prefill-vuoto.
# Uso: sbatch slurm/algebra_grafico_gpu.sbatch prova       (prova tecnica fuori dal lotto, limite largo di 2048 token)
#      sbatch slurm/algebra_grafico_gpu.sbatch inferenza   (lotto, budget registrato in config/algebra_grafico/sviluppo-1.json)
#      sbatch slurm/algebra_grafico_gpu.sbatch nt          (§28.10: C3 con la bianca della neutra e il testo integrale della
#                                                           trascritta sulle 32 domande algebriche, config
#                                                           config/algebra_grafico/sviluppo-1-neutra-trascritta.json)
#      sbatch slurm/algebra_grafico_gpu.sbatch think       (§28.11: gli stessi ingressi col prompt che finisce con <think>
#                                                           aperto, contratto f1-think-aperto, config
#                                                           config/algebra_grafico/sviluppo-1-neutra-trascritta-think.json)
#      sbatch slurm/algebra_grafico_gpu.sbatch tt          (§28.12: Violetto congelato col solo testo della trascritta e il
#                                                           prompt che finisce con <think> aperto, config
#                                                           config/algebra_grafico/sviluppo-1-trascritta-think.json)
#      sbatch --time=00:30:00 slurm/algebra_grafico_gpu.sbatch caricamento
#                                                          (collaudo del caricamento comune: C3 da solo col percorso di
#                                                           limite_vl.caricamento e riferimento_c3, impronta, config e
#                                                           precisioni, CVYDP/figura a batch 1 contro il 32730, prompt
#                                                           di Violetto di QJY3U contro il 32777)
#SBATCH --job-name=lvl-algebra-gpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
mode=${1:?prova, inferenza, nt, think, tt o caricamento}
source /home/lebone/vision_limite/config/paths.env
cfg=config/algebra_grafico/sviluppo-1.json
if [[ $mode == nt ]]; then cfg=config/algebra_grafico/sviluppo-1-neutra-trascritta.json; fi
if [[ $mode == think ]]; then cfg=config/algebra_grafico/sviluppo-1-neutra-trascritta-think.json; fi
if [[ $mode == tt ]]; then cfg=config/algebra_grafico/sviluppo-1-trascritta-think.json; fi
if [[ $mode == inferenza || $mode == nt || $mode == think || $mode == tt || $mode == caricamento ]]; then export CONFIG_PATH=$cfg; else export CONFIG_PATH=-; fi
export SEED=0
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/algebra-grafico"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
pac="$DATA_ROOT/algebra-grafico/sviluppo-1"
case $mode in
  prova)
    out="$OUTPUT_ROOT/algebra-grafico/prova-${SLURM_JOB_ID}"
    if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py prova --pacchetto "$pac" --out "$out" --max-nuovi 2048; then
      ledger_note ok "algebra dal grafico: prova tecnica del budget (fuori dal lotto, 2048 token) -> $out/prova.json"
    else
      ledger_note failed "algebra dal grafico: prova tecnica non conforme o interrotta -> $out"
      exit 1
    fi ;;
  inferenza)
    out="$OUTPUT_ROOT/algebra-grafico/inferenza-${SLURM_JOB_ID}"
    if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py inferenza --config "$cfg" --out "$out"; then
      ledger_note ok "algebra dal grafico: inferenza del lotto nelle tre condizioni -> $out/inferenza.json"
    else
      ledger_note failed "algebra dal grafico: inferenza non conforme o interrotta -> $out"
      exit 1
    fi ;;
  nt)
    out="$OUTPUT_ROOT/algebra-grafico/neutra-trascritta-${SLURM_JOB_ID}"
    if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py nt-inferenza --config "$cfg" --out "$out"; then
      ledger_note ok "algebra dal grafico: inferenza neutra_trascritta (32 domande algebriche) -> $out/inferenza.json"
    else
      ledger_note failed "algebra dal grafico: inferenza neutra_trascritta non conforme o interrotta -> $out"
      exit 1
    fi ;;
  think)
    out="$OUTPUT_ROOT/algebra-grafico/neutra-trascritta-think-${SLURM_JOB_ID}"
    if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py nt-inferenza --config "$cfg" --out "$out"; then
      ledger_note ok "algebra dal grafico: inferenza neutra_trascritta col <think> aperto (32 domande algebriche) -> $out/inferenza.json"
    else
      ledger_note failed "algebra dal grafico: inferenza neutra_trascritta col <think> aperto non conforme o interrotta -> $out"
      exit 1
    fi ;;
  tt)
    out="$OUTPUT_ROOT/algebra-grafico/trascritta-think-${SLURM_JOB_ID}"
    if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py nt-inferenza --config "$cfg" --out "$out"; then
      ledger_note ok "algebra dal grafico: inferenza trascritta di Violetto col <think> aperto (32 domande algebriche) -> $out/inferenza.json"
    else
      ledger_note failed "algebra dal grafico: inferenza trascritta di Violetto col <think> aperto non conforme o interrotta -> $out"
      exit 1
    fi ;;
  caricamento)
    out="$OUTPUT_ROOT/algebra-grafico/collaudo-caricamento-${SLURM_JOB_ID}.json"
    if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py collaudo-caricamento --out "$out"; then
      ledger_note ok "caricamento comune di C3: adapter 32194/3605, config e precisioni conformi, CVYDP/figura a batch 1 uguale al 32730 token per token con EOS, prompt di Violetto di QJY3U uguale al 32777 (solo C3 residente) -> $out"
    else
      ledger_note failed "caricamento comune di C3: collaudo non conforme o interrotto -> $out"
      exit 1
    fi ;;
  *) echo "modo sconosciuto: $mode" >&2; exit 2 ;;
esac
