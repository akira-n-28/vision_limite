#!/usr/bin/env bash
# Costruisce l'ambiente Python OFFLINE da wheel già scaricate. Job solo CPU.
#
# Input (variabili d'ambiente al momento di sbatch, oppure default):
#   ENV_MODE   uv (solo verifica ed estrazione, senza lock o wheel) | install (default)
#   LOCK_DIR   cartella con pyproject.toml + uv.lock (default env/ o env-evals/)
#   UV_TARBALL tarball di uv scaricato con fetch.sh (default: $TOOLS_DIR/uv-x86_64-unknown-linux-gnu.tar.gz)
#   BASE_PYTHON interprete 3.12 del nodo (default: /usr/bin/python3)
#   ENV_NAME   main (training e serving, default) | evals (client del valutatore, senza torch né vLLM)
# Output: un ambiente NUOVO in $VENVS_DIR/build-<jobid> (evals: evals-build-<jobid>). Non tocca
# ambienti esistenti. Per adottarlo, dopo aver letto il log:  ln -sfn build-<jobid> $VENVS_DIR/current
# (evals: ln -sfn evals-build-<jobid> $VENVS_DIR/evals-current)
#SBATCH --job-name=lvl-env
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
source slurm/prologue.sh
lagrange_prologue cpu

ENV_NAME=${ENV_NAME:-main}
case "$ENV_NAME" in
  main)  LOCK_DIR=${LOCK_DIR:-$PROJECT_ROOT/env} ;;
  evals) LOCK_DIR=${LOCK_DIR:-$PROJECT_ROOT/env-evals} ;;
  *) echo "ENV_NAME sconosciuto: $ENV_NAME (main|evals)" >&2; exit 2 ;;
esac
ENV_MODE=${ENV_MODE:-install}
[[ $ENV_MODE == uv || $ENV_MODE == install ]] || { echo "ENV_MODE non valido" >&2; exit 2; }
export UV_OFFLINE=1 UV_NO_PROGRESS=1 UV_CACHE_DIR="$CACHE_ROOT/uv"
UV="$TOOLS_DIR/uv"
if [[ ! -x $UV ]]; then
  UV_TARBALL=${UV_TARBALL:-$TOOLS_DIR/uv-x86_64-unknown-linux-gnu.tar.gz}
  UV_TARBALL=$(/usr/bin/python3 -I scripts/download_paths.py dest "$UV_TARBALL")
  if [[ ! -f $UV_TARBALL || ! -f $UV_TARBALL.sha256 || -L $UV_TARBALL.sha256 ]]; then
    echo "manca il tarball di uv o il suo SHA-256: $UV_TARBALL" >&2
    ledger_note failed "uv: tarball o digest assente"
    exit 1
  fi
  want=$(awk 'NF { print $1 }' "$UV_TARBALL.sha256")
  got=$(sha256sum "$UV_TARBALL" | awk '{print $1}')
  if [[ ! $want =~ ^[0-9a-f]{64}$ || $want != "$got" ]]; then
    echo "SHA-256 del tarball di uv non corrisponde" >&2
    ledger_note failed "uv sha256"
    exit 1
  fi
  dir="$TOOLS_DIR/extract-$SLURM_JOB_ID"
  mkdir "$dir"
  tar -xzf "$UV_TARBALL" -C "$dir"
  bin=$(find "$dir" -name uv -type f -print -quit)
  [[ -n $bin ]] || { ledger_note failed "uv assente nel tarball"; exit 1; }
  install -m 755 "$bin" "$dir/uv.new"
  mv -f "$dir/uv.new" "$UV"
fi
"$UV" --version
if [[ $ENV_MODE == uv ]]; then
  ledger_note ok "uv in $UV"
  exit 0
fi
LOCK_DIR=$(/usr/bin/python3 -I scripts/download_paths.py dest "$LOCK_DIR")
BASE_PYTHON=${BASE_PYTHON:-$(command -v python3.12 || echo /usr/bin/python3)}
EXPORT_ARGS=(--frozen --offline --no-emit-project --no-dev)
case $ENV_NAME in
  main)
    PREFIX=build
    LOCAL_PKGS=("$PROJECT_ROOT/third_party/limite-violetto") ;;  # plugin vLLM di Limite
  evals)
    PREFIX=evals-build
    EVALS_SRC=$PROJECT_ROOT/third_party/limite-violetto/limite-evals
    # verifiers: copia locale al commit fissato da limite-evals; versione dinamica (hatch-vcs)
    # forzata a quella dei metadati statici nel lock (env-evals/pyproject.toml).
    LOCAL_PKGS=("$PROJECT_ROOT/third_party/verifiers" "$EVALS_SRC/packages/limite-evals-core"
                "$EVALS_SRC/packages/olmo-hybrid-vllm-plugin" "$EVALS_SRC")
    EXPORT_ARGS+=(--no-emit-package verifiers)
    verifiers_version=$(awk '$0 == "name = \"verifiers\"" { getline; gsub(/"/, "", $3); print $3; exit }' "$LOCK_DIR/uv.lock")
    [[ -n $verifiers_version ]] || { echo "versione di verifiers non trovata in $LOCK_DIR/uv.lock" >&2; exit 1; }
    export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VERIFIERS=$verifiers_version ;;
esac
for pkg in "${LOCAL_PKGS[@]}"; do
  test -f "$pkg/pyproject.toml" || { echo "pacchetto locale mancante: $pkg" >&2; exit 1; }
done
mkdir -p "$VENVS_DIR"
NEW_ENV="$VENVS_DIR/${PREFIX}-${SLURM_JOB_ID}"

test -f "$LOCK_DIR/uv.lock" || { echo "manca $LOCK_DIR/uv.lock" >&2; exit 1; }
test -d "$WHEELHOUSE" || { echo "manca $WHEELHOUSE" >&2; exit 1; }
"$BASE_PYTHON" --version
[[ $("$BASE_PYTHON" -I -c 'import sys; print(sys.version_info[:2] == (3, 12))') == True ]] \
  || { echo "serve Python 3.12 come BASE_PYTHON" >&2; exit 1; }

reqs="$OUTPUT_ROOT/env/requirements-${SLURM_JOB_ID}.txt"
mkdir -p "$OUTPUT_ROOT/env"
(cd "$LOCK_DIR" && "$UV" export "${EXPORT_ARGS[@]}" --format requirements-txt -o "$reqs")
# Sorgenti URL (es. la wheel di vLLM nel caso B): il job è offline, quindi le punto alla copia
# già scaricata nel wheelhouse; l'hash del lock (--hash) resta e viene verificato da uv.
url_re='^([A-Za-z0-9._-]+) @ https://[^ ]+/([^/ ]+\.whl)(.*)$'
while IFS= read -r line; do
  if [[ $line =~ $url_re ]]; then
    fname=${BASH_REMATCH[2]//%2B/+}
    [[ -f $WHEELHOUSE/$fname ]] && line="${BASH_REMATCH[1]} @ file://$WHEELHOUSE/$fname${BASH_REMATCH[3]}"
  fi
  printf '%s\n' "$line"
done < "$reqs" > "$reqs.local"
mv -f "$reqs.local" "$reqs"
if grep -E '^[A-Za-z0-9._-]+ @ https://' "$reqs"; then
  echo "sorgenti URL senza copia locale nel wheelhouse (sopra): il job è offline, mi fermo" >&2
  exit 1
fi
grep -E ' @ file://' "$reqs" | cut -c1-200 || true
echo "requisiti: $(grep -c '==' "$reqs") pacchetti ($reqs)"
# Prima di creare il venv: ogni requisito del lock deve avere la sua wheel nel wheelhouse (il job è offline e non
# scarica). Elenca con nome e versione tutti quelli che mancano e si ferma senza creare nulla.
"$BASE_PYTHON" -I - "$reqs" "$WHEELHOUSE" << 'PY' || { echo "requisiti senza wheel nel wheelhouse (sopra): nessun venv creato" >&2; exit 1; }
import os, re, sys
reqs, wheelhouse = sys.argv[1], sys.argv[2]
def norm(name):
    return re.sub(r"[-_.]+", "_", name).lower()
have = {(norm(f.split("-")[0]), f.split("-")[1]) for f in os.listdir(wheelhouse) if f.endswith(".whl")}
n, missing = 0, []
for line in open(reqs, encoding="utf-8"):
    pinned = re.match(r"([A-Za-z0-9._-]+)==([^\s;\\]+)", line)
    local = re.match(r"([A-Za-z0-9._-]+) @ file://(\S+)", line)
    if pinned:
        n += 1
        if (norm(pinned[1]), pinned[2]) not in have:
            missing.append(f"{pinned[1]} {pinned[2]}")
    elif local:
        n += 1
        if not os.path.isfile(local[2]):
            missing.append(f"{local[1]} {os.path.basename(local[2])}")
for item in missing:
    print("manca:", item)
print(f"wheel nel wheelhouse per {n - len(missing)} requisiti su {n}")
sys.exit(1 if missing else 0)
PY

"$UV" venv --python "$BASE_PYTHON" "$NEW_ENV"
srun "$UV" pip install --offline --no-index --find-links "$WHEELHOUSE" \
    --python "$NEW_ENV/bin/python" -r "$reqs"

# Pacchetti locali senza dipendenze (le loro dipendenze sono già nel lock; serve hatchling nel
# wheelhouse per la build offline)
for pkg in "${LOCAL_PKGS[@]}"; do
  "$UV" pip install --offline --no-index --find-links "$WHEELHOUSE" --no-deps \
      --python "$NEW_ENV/bin/python" "$pkg"
done

"$UV" pip freeze --python "$NEW_ENV/bin/python" > "$OUTPUT_ROOT/env/freeze-${SLURM_JOB_ID}.txt"

if [[ $ENV_NAME == evals ]]; then
  # Client del valutatore: import principali, CLI, e niente torch/vLLM (l'engine è il venv main).
  "$NEW_ENV/bin/python" -I -c 'import datasets, huggingface_hub, limite_evals, limite_evals_core, math_verify, verifiers; print("datasets", datasets.__version__, "huggingface_hub", huggingface_hub.__version__, "math_verify ok, verifiers ok")'
  "$NEW_ENV/bin/limite-eval" --help > /dev/null && echo "limite-eval --help: ok"
  for mod in torch vllm; do
    if "$NEW_ENV/bin/python" -I -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('$mod') is None)"; then
      echo "attenzione: $mod è installato nel client del valutatore (non previsto)" >&2
    fi
  done
  echo "ambiente pronto: $NEW_ENV"
  ledger_note ok "env $NEW_ENV (evals) da $LOCK_DIR"
  exit 0
fi

"$NEW_ENV/bin/python" -I -c 'import torch, transformers; print("torch", torch.__version__, "cuda build", torch.version.cuda); print("transformers", transformers.__version__)'
# torchvision/torchaudio devono avere la stessa build CUDA di torch; transformers.modeling_utils
# importa torchvision (import pigro: `import transformers` da solo non lo verifica).
"$NEW_ENV/bin/python" -I -c 'import torch, torchvision, torchaudio, torchcodec, transformers.modeling_utils; print("torchvision", torchvision.__version__, "torchaudio", torchaudio.__version__, "torchcodec", torchcodec.__version__, "ops nms:", torch.ops.torchvision.nms is not None)'
# Il pacchetto del progetto non sta nel venv: gli script lo importano da src/ (sys.path.insert(0, ROOT/"src")).
"$NEW_ENV/bin/python" -I -c "import sys; sys.path.insert(0, '$PROJECT_ROOT/src'); import torch, transformers, limite_vl; print('python', sys.version.split()[0], sys.executable); print('import torch, transformers, limite_vl: ok; limite_vl da', limite_vl.__file__)"

# Nessuna libreria nativa compilata per un'altra CUDA (es. wheel PyPI per cu130 con torch cu129:
# job 29375 torchvision, job 29379 torchcodec). Solo intestazioni ELF, nessun caricamento.
if command -v readelf > /dev/null; then
  cuda_major=$("$NEW_ENV/bin/python" -I -c 'import torch; print(torch.version.cuda.split(".")[0])')
  bad=$( { find "$NEW_ENV/lib" -type f \( -name '*.so' -o -name '*.so.*' \) -print0 \
           | xargs -0 -n 50 readelf -d 2> /dev/null || true; } \
    | awk -v want="$cuda_major" '/^File: /{f=$2}
        /\(NEEDED\)/ && match($0, /lib(cudart|nvrtc|cublas|cublasLt|nvJitLink)\.so\.[0-9]+/) {
          s = substr($0, RSTART, RLENGTH); n = split(s, p, "."); if (p[n] != want) print f " -> " s }')
  if [[ -n $bad ]]; then
    echo "librerie per una CUDA diversa da $cuda_major (torch):" >&2
    echo "$bad" >&2
    exit 1
  fi
  echo "librerie native: nessuna dipendenza da CUDA diversa da $cuda_major"
else
  echo "readelf assente: controllo delle librerie CUDA saltato" >&2
fi
"$NEW_ENV/bin/python" -I -c 'import vllm; print("vllm", vllm.__version__)' || echo "vllm non importabile in CPU (da verificare in un job GPU)"
echo "ambiente pronto: $NEW_ENV"
ledger_note ok "env $NEW_ENV da $LOCK_DIR"
