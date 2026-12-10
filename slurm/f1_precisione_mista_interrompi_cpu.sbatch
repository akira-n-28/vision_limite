#!/usr/bin/env bash
# Collaudo della ripresa con la precisione mista nel trainer operativo (docs/SCHEDA_PILOTA_1.md §26.5). Sorveglia il
# job GPU della ricetta config/runs/c3-mm1-mista-ripresa.json (destinazione preparata da
# f1_precisione_mista_integrazione_cpu.sbatch prepara con la stessa ricetta) e lo interrompe con scancel durante la
# valutazione del passo 3.501: dopo la riga «valutazione passo 3501: lettere-sviluppo» del log e prima di quella di
# elenco-sviluppo. Poi rilancia lo stesso train.sbatch, che riprende dal checkpoint del passo 3.501, trova
# lettere-sviluppo già presente, rifà elenco-sviluppo e prosegue fino alla fine; dopo la sua riuscita (afterok) il
# confronto col collaudo 32264 e col run continuo c3-mm1-mista-collaudo (job 32403). Sorveglia dal cluster, senza
# dipendere dalla connessione del Mac: si lancia con una dipendenza «after» dal job GPU, quindi parte quando il job
# GPU parte.
# Uso: sbatch --dependency=after:<job GPU> --kill-on-invalid-dep=yes slurm/f1_precisione_mista_interrompi_cpu.sbatch <job GPU>
#      sbatch slurm/f1_precisione_mista_interrompi_cpu.sbatch verifica
#        (comandi SLURM disponibili sul nodo e sbatch --test-only del rilancio; nessun job toccato o inviato)
# Esce con 0 se l'interruzione è avvenuta nella finestra e i due job sono stati inviati; 3 se la finestra è mancata
# (il job GPU prosegue senza interruzione e non si rilancia nulla); 2 per argomenti o ambiente non validi.
#SBATCH --job-name=lvl-pmista-interrompi
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
uso="uso: sbatch [--dependency=after:<job GPU> --kill-on-invalid-dep=yes] slurm/f1_precisione_mista_interrompi_cpu.sbatch <job GPU>|verifica"
(( $# == 1 )) || { echo "$uso" >&2; exit 2; }
[[ $1 == verifica || $1 =~ ^[0-9]+$ ]] || { echo "$uso" >&2; exit 2; }
source /home/lebone/vision_limite/config/paths.env
ricetta=config/runs/c3-mm1-mista-ripresa.json
export SEED=- CONFIG_PATH="$ricetta"
cd "$PROJECT_ROOT"
source slurm/prologue.sh
lagrange_prologue cpu
continuo=config/runs/c3-mm1-mista-collaudo.json
dest="$OUTPUT_ROOT/runs/c3-mm1-mista-ripresa"
passo=3501 dopo=lettere-sviluppo prima=elenco-sviluppo
test -f "$ricetta"
test -f "$continuo"
# sacct non si usa: dai nodi di calcolo non raggiunge slurmdbd (job 32420); squeue e scontrol parlano con slurmctld
for c in squeue scontrol scancel sbatch; do
  command -v "$c" > /dev/null || { echo "$c non disponibile sul nodo" >&2; exit 2; }
done

if [[ $1 == verifica ]]; then
  echo "comandi: $(command -v squeue scontrol scancel sbatch | tr '\n' ' ')"
  echo "questo job in coda: $(squeue -h -j "$SLURM_JOB_ID" -o '%i %j %T')"
  test "$(squeue -h -j "$SLURM_JOB_ID" -o %T)" == RUNNING
  scontrol show job "$SLURM_JOB_ID" | grep -o 'JobState=RUNNING' 
  echo "sbatch --test-only del rilancio:"
  sbatch --test-only --time=01:30:00 slurm/train.sbatch "$ricetta" 2>&1
  ledger_note ok "sorveglianza della ripresa con la precisione mista, verifica: squeue, scontrol, scancel e sbatch funzionanti sul nodo, sbatch --test-only del rilancio accettato"
  exit 0
fi

job=$1
log="$OUTPUT_ROOT/logs/lvl-train-$job.out"
mancata() {
  echo "MANCATA: $1" >&2
  ledger_note failed "sorveglianza della ripresa con la precisione mista: interruzione del job $job mancata ($1); nessun rilancio"
  exit 3
}
echo "sorveglio il job $job ($log): scancel dopo «valutazione passo $passo: $dopo», prima di «$prima»"
scade=$((SECONDS + 1500))
while true; do
  (( SECONDS < scade )) || mancata "scaduto il tempo di sorveglianza"
  stato=$(squeue -h -j "$job" -o %T 2> /dev/null || true)
  if [[ -f $log ]]; then
    if grep -q "^CONFIG_PATH=" "$log" && ! grep -qxF "CONFIG_PATH=$ricetta" "$log"; then
      echo "il job $job non è della ricetta $ricetta: $(grep -m1 '^CONFIG_PATH=' "$log")" >&2
      exit 2
    fi
    if grep -q "^valutazione passo $passo: $prima" "$log"; then mancata "valutazione del passo $passo già completata"; fi
    if grep -q "^valutazione passo $passo: $dopo" "$log"; then
      grep -qxF "CONFIG_PATH=$ricetta" "$log" || { echo "log del job $job senza CONFIG_PATH=$ricetta" >&2; exit 2; }
      scancel "$job"
      echo "scancel $job: $(date --iso-8601=seconds), dopo «$(grep -m1 "^valutazione passo $passo: $dopo" "$log")»"
      break
    fi
  fi
  case "$stato" in PENDING|CONFIGURING|RUNNING) ;; *) mancata "job $job non più in coda (stato «$stato»)" ;; esac
  sleep 1
done

# fine del job interrotto: fuori dalla coda, cancellato secondo slurmstepd (riga «*** JOB <id> ON <nodo> CANCELLED AT»
# nel log degli errori), senza la valutazione di elenco-sviluppo del passo
for _ in $(seq 120); do
  [[ -z $(squeue -h -j "$job" -o %T 2> /dev/null || true) ]] && break
  sleep 5
done
[[ -z $(squeue -h -j "$job" -o %T 2> /dev/null || true) ]] || { echo "job $job ancora in coda dopo 10 minuti" >&2; exit 1; }
err="${log%.out}.err"
grep -E "\*\*\* JOB $job ON [^ ]+ CANCELLED AT " "$err" || { echo "job $job: nessuna cancellazione in $err" >&2; exit 1; }
if grep -q "^valutazione passo $passo: $prima" "$log"; then mancata "elenco-sviluppo completata prima dello scancel"; fi
test -d "$dest/checkpoint/passo-$(printf %06d "$passo")" || { echo "manca il checkpoint del passo $passo in $dest" >&2; exit 1; }
printf '%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$job" lvl-train cancelled \
  "interrotto con scancel dal job $SLURM_JOB_ID durante la valutazione del passo $passo (dopo $dopo, prima di $prima) per il collaudo della ripresa con la precisione mista" \
  >> runs/ledger.tsv

# rilancio dello stesso comando e confronto dopo la sua riuscita
r=$(sbatch --parsable --time=01:30:00 slurm/train.sbatch "$ricetta")
printf '%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$r" lvl-train submitted \
  "ripresa di $ricetta dopo l'interruzione del job $job: stesso train.sbatch, dal checkpoint del passo $passo con la valutazione da completare (inviato dal job $SLURM_JOB_ID); 1 GPU 4 CPU 64G 1 h 30 min; commit $(git rev-parse --short HEAD)" \
  >> runs/ledger.tsv
k=$(sbatch --parsable --dependency=afterok:"$r" --kill-on-invalid-dep=yes \
  slurm/f1_precisione_mista_integrazione_cpu.sbatch confronto "$ricetta" "$continuo")
printf '%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$k" lvl-pmista-integrazione submitted \
  "integrazione della precisione mista, confronto di $ricetta (interrotta in $job, ripresa in $r) contro il collaudo 32264 e contro il run continuo $continuo, dopo la riuscita di $r (inviato dal job $SLURM_JOB_ID); 0 GPU 2 CPU 16G 45 min; commit $(git rev-parse --short HEAD)" \
  >> runs/ledger.tsv
echo "ripresa: job $r; confronto: job $k (afterok:$r)"
ledger_note ok "sorveglianza della ripresa con la precisione mista: job $job interrotto durante la valutazione del passo $passo dopo $dopo; ripresa $r, confronto $k"
